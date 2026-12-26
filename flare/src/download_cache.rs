/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Inspection and reclamation for the Hugging Face download transport cache.
//!
//! `flare download` fetches prepared cores through one shared tree per download
//! parent. The root lives at `<parent>/transport/hub/v1` and contains a version
//! marker, blobs scoped by endpoint and repository, per-content transfer locks,
//! resumable partials, quarantined suspect bytes, and repository metadata whose
//! snapshot entries are hardlinks into the scoped blob store. Older Flare
//! releases created Hugging Face trees directly in `--cache-dir` and under the
//! model cache's `staging/trees`; those remain recognizable and recoverable.
//!
//! Inspection is read-only. Reclamation removes only data whose transfer lock is
//! free, preserves the transport root and its marker, and never removes lock
//! inodes.

use std::{
    collections::{HashMap, HashSet},
    fs,
    io::{self, Read, Write},
    path::{Component, Path, PathBuf},
};

use serde::Serialize;

use flare_helios::core::cache::{is_legacy_hub_transport, remove_file};

const VERSION: &[u8] = b"flare-hub-transport 1\n";
const LEGACY_PREFIX: &str = ".flare-hub-staging-";
const ROOT: [&str; 3] = ["transport", "hub", "v1"];

type Failure = Box<dyn std::error::Error>;

/// Shared transport root below one download parent.
pub fn root(parent: &Path) -> PathBuf {
    ROOT.iter()
        .fold(parent.to_path_buf(), |path, name| path.join(name))
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Marker {
    Missing,
    Valid,
    Foreign,
}

const MAX_REF_FILE_BYTES: u64 = 256;

enum RealDir {
    Dir(PathBuf),
    Missing,
    NotDir,
}

fn strip_trailing_separators(path: &Path) -> PathBuf {
    path.components().collect()
}

fn is_real_dir(path: &Path) -> bool {
    let clean = strip_trailing_separators(path);
    fs::symlink_metadata(&clean).is_ok_and(|metadata| metadata.is_dir())
}

fn is_permission_denied(error: &Failure) -> bool {
    error.downcast_ref::<io::Error>().is_some_and(|io_error| {
        matches!(
            io_error.kind(),
            io::ErrorKind::PermissionDenied | io::ErrorKind::ReadOnlyFilesystem
        )
    })
}

fn real_dir_chain(base: &Path, components: &[&str]) -> io::Result<RealDir> {
    let mut current = strip_trailing_separators(base);
    match fs::symlink_metadata(&current) {
        Ok(metadata) if metadata.is_dir() => {}
        Ok(_) => return Ok(RealDir::NotDir),
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(RealDir::Missing),
        Err(error) => return Err(error),
    }
    for component in components {
        current.push(component);
        match fs::symlink_metadata(&current) {
            Ok(metadata) if metadata.is_dir() => {}
            Ok(_) => return Ok(RealDir::NotDir),
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(RealDir::Missing),
            Err(error) => return Err(error),
        }
    }
    Ok(RealDir::Dir(current))
}

fn names_match(left: &str, right: &str) -> bool {
    #[cfg(windows)]
    {
        left.eq_ignore_ascii_case(right)
    }
    #[cfg(not(windows))]
    {
        left == right
    }
}

fn component_matches_root(component: &std::ffi::OsStr, expected: &str) -> bool {
    component
        .to_str()
        .is_some_and(|name| names_match(name, expected))
}

fn real_transport_root_chain(parent: &Path) -> io::Result<Option<PathBuf>> {
    let mut current = strip_trailing_separators(parent);
    for component in ROOT {
        current.push(component);
        match fs::symlink_metadata(&current) {
            Ok(metadata) if metadata.is_dir() => {}
            Ok(_) => return Ok(None),
            Err(error)
                if matches!(
                    error.kind(),
                    io::ErrorKind::NotFound | io::ErrorKind::NotADirectory
                ) =>
            {
                return Ok(None);
            }
            Err(error) => return Err(error),
        }
    }
    Ok(Some(current))
}

fn real_transport_root(parent: &Path) -> io::Result<Option<PathBuf>> {
    match fs::metadata(parent) {
        Ok(metadata) if metadata.is_dir() => {}
        Ok(_) => return Ok(None),
        Err(error)
            if matches!(
                error.kind(),
                io::ErrorKind::NotFound | io::ErrorKind::NotADirectory
            ) =>
        {
            return Ok(None);
        }
        Err(error) => return Err(error),
    }
    real_transport_root_chain(parent)
}

fn is_real_transport_root(root: &Path) -> io::Result<bool> {
    let clean = strip_trailing_separators(root);
    // Require the standard `<parent>/transport/hub/v1` suffix and verify
    // `transport`, `transport/hub`, and `transport/hub/v1` in ancestor-first
    // order so symlinked intermediate directories and suffix `..` traversals
    // are rejected before touching leaf paths, while valid `..`-containing
    // parent paths remain accepted.
    if let Some(v1_name) = clean.file_name()
        && component_matches_root(v1_name, ROOT[2])
        && let Some(hub) = clean.parent()
        && let Some(hub_name) = hub.file_name()
        && component_matches_root(hub_name, ROOT[1])
        && let Some(transport) = hub.parent()
        && let Some(transport_name) = transport.file_name()
        && component_matches_root(transport_name, ROOT[0])
        && let Some(parent) = transport.parent()
    {
        if parent.as_os_str().is_empty() {
            return Ok(real_transport_root_chain(parent)?.is_some());
        }
        return Ok(real_transport_root(parent)?.is_some());
    }
    Ok(false)
}

#[cfg(unix)]
fn open_regular_nofollow(path: &Path) -> io::Result<Option<fs::File>> {
    use std::os::unix::fs::OpenOptionsExt;
    let file = match fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(path)
    {
        Ok(file) => file,
        Err(error) if matches!(error.raw_os_error(), Some(libc::ELOOP) | Some(libc::ENXIO)) => {
            return Ok(None);
        }
        Err(error) => return Err(error),
    };
    if !file.metadata()?.is_file() {
        return Ok(None);
    }
    Ok(Some(file))
}

#[cfg(not(unix))]
fn open_regular_nofollow(path: &Path) -> io::Result<Option<fs::File>> {
    if !fs::symlink_metadata(path)?.is_file() {
        return Ok(None);
    }
    let file = fs::File::open(path)?;
    if !file.metadata()?.is_file() {
        return Ok(None);
    }
    Ok(Some(file))
}

fn ensure_real_dir_chain(base: &Path, components: &[&str]) -> io::Result<PathBuf> {
    let not_real_dir = |path: &Path| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("transport path is not a real directory: {}", path.display()),
        )
    };
    let mut current = base.to_path_buf();
    if !is_real_dir(&current) {
        return Err(not_real_dir(&current));
    }
    for component in components {
        current.push(component);
        match fs::symlink_metadata(&current) {
            Ok(metadata) if metadata.is_dir() => {}
            Ok(_) => return Err(not_real_dir(&current)),
            Err(error) if error.kind() == io::ErrorKind::NotFound => {
                match fs::create_dir(&current) {
                    Ok(()) => {}
                    Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {
                        if !is_real_dir(&current) {
                            return Err(not_real_dir(&current));
                        }
                    }
                    Err(error) => return Err(error),
                }
            }
            Err(error) => return Err(error),
        }
    }
    Ok(current)
}

impl Marker {
    fn read(root: &Path) -> io::Result<Self> {
        let path = root.join("version");
        let Some(file) = (match open_regular_nofollow(&path) {
            Ok(file) => file,
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(Self::Missing),
            Err(error) => return Err(error),
        }) else {
            return Ok(Self::Foreign);
        };
        if file.metadata()?.len() != VERSION.len() as u64 {
            return Ok(Self::Foreign);
        }
        let mut bytes = Vec::with_capacity(VERSION.len() + 1);
        file.take(VERSION.len() as u64 + 1)
            .read_to_end(&mut bytes)?;
        if bytes == VERSION {
            Ok(Self::Valid)
        } else {
            Ok(Self::Foreign)
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Missing => "missing",
            Self::Valid => "valid",
            Self::Foreign => "foreign",
        }
    }
}

/// Read-only description of one download parent's transport cache.
#[derive(Debug, Serialize)]
pub struct Inspection {
    pub parent: String,
    pub transport: TransportInspection,
    pub legacy: LegacyInspection,
}

#[derive(Debug, Serialize)]
pub struct TransportInspection {
    pub root: String,
    pub present: bool,
    pub marker: String,
    /// A shared acquisition lease or an exclusive reclamation lease is held.
    pub acquisition_active: bool,
    /// Totals across every scope below `blobs/`.
    pub blobs: BlobInspection,
    pub scopes: Vec<ScopeInspection>,
    pub repositories: Vec<RepositoryInspection>,
    /// Apparent bytes of unique inodes below the root, including lock inodes.
    pub retained_bytes: u64,
}

#[derive(Debug, Default, Serialize)]
pub struct BlobInspection {
    pub complete_files: usize,
    pub complete_bytes: u64,
    pub partial_files: usize,
    pub partial_bytes: u64,
    pub quarantined_files: usize,
    pub quarantined_bytes: u64,
    pub adopted_files: usize,
    pub adopted_bytes: u64,
    pub lock_files: usize,
    pub unknown_files: usize,
    pub active_files: usize,
    pub active_bytes: u64,
}

impl BlobInspection {
    fn add(&mut self, other: &Self) {
        self.complete_files += other.complete_files;
        self.complete_bytes += other.complete_bytes;
        self.partial_files += other.partial_files;
        self.partial_bytes += other.partial_bytes;
        self.quarantined_files += other.quarantined_files;
        self.quarantined_bytes += other.quarantined_bytes;
        self.adopted_files += other.adopted_files;
        self.adopted_bytes += other.adopted_bytes;
        self.lock_files += other.lock_files;
        self.unknown_files += other.unknown_files;
        self.active_files += other.active_files;
        self.active_bytes += other.active_bytes;
    }
}

#[derive(Debug, Serialize)]
pub struct ScopeInspection {
    pub scope: String,
    pub blobs: BlobInspection,
    /// Apparent bytes of unique inodes in this scope.
    pub retained_bytes: u64,
}

#[derive(Debug, Serialize)]
pub struct RepositoryInspection {
    pub scope: String,
    pub folder: String,
    pub refs: Vec<RefInspection>,
    pub snapshots: Vec<SnapshotInspection>,
}

#[derive(Debug, Serialize)]
pub struct RefInspection {
    pub revision: String,
    pub commit: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct SnapshotInspection {
    pub commit: String,
    pub files: usize,
    /// Apparent bytes; snapshot entries are hardlinks into the blob store.
    pub bytes: u64,
}

#[derive(Debug, Default, Serialize)]
pub struct LegacyInspection {
    pub trees: Vec<LegacyTreeInspection>,
    pub complete_bytes: u64,
    pub partial_bytes: u64,
    pub active_trees: usize,
}

#[derive(Debug, Serialize)]
pub struct LegacyTreeInspection {
    pub path: String,
    pub kind: String,
    pub active: bool,
    pub complete_files: usize,
    pub complete_bytes: u64,
    pub partial_files: usize,
    pub partial_bytes: u64,
    pub unknown_files: usize,
}

/// Reclamation totals and the bytes retained in each surviving scope.
#[derive(Debug, Default, Serialize)]
pub struct Reclaimed {
    pub present: bool,
    pub marker: String,
    /// An acquisition lease was held, so new-root reclamation was skipped.
    pub acquisition_active: bool,
    pub repository_refs: usize,
    pub snapshot_files: usize,
    pub complete_files: usize,
    pub complete_bytes: u64,
    pub partial_files: usize,
    pub partial_bytes: u64,
    pub quarantined_files: usize,
    pub quarantined_bytes: u64,
    pub adopted_files: usize,
    pub adopted_bytes: u64,
    /// Blobs, partials, or transient files skipped because their lock is held.
    pub active_files: usize,
    pub active_bytes: u64,
    pub retained: Vec<RetainedScope>,
    pub legacy_trees: usize,
    pub legacy_bytes: u64,
    pub legacy_active: usize,
    /// Legacy trees preserved because they contain files this command does not recognize.
    pub legacy_unknown_trees: usize,
    /// Explicit legacy directories preserved because they have no operation lease.
    pub legacy_unverified: usize,
    /// Apparent bytes of unique inodes that remain below the transport root.
    pub retained_bytes: u64,
}

/// Transport copies reclaimed after one successful installation.
#[derive(Debug, Default, Serialize)]
pub struct Consumed {
    /// An acquisition lease was held, so this commit was deferred.
    pub acquisition_active: bool,
    /// The commit was recorded for reclamation by a later successful cleanup.
    pub deferred: bool,
    pub snapshot_files: usize,
    pub complete_files: usize,
    /// Apparent size of blobs whose last link was removed.
    pub complete_bytes: u64,
}

#[derive(Debug, Serialize)]
pub struct RetainedScope {
    pub scope: String,
    pub retained_bytes: u64,
    pub active_files: usize,
    pub active_bytes: u64,
}

/// Inspect the transport cache below `parent` and legacy Hugging Face trees below
/// `model_root` and `parent`.
pub fn inspect(parent: &Path, model_root: &Path) -> Result<Inspection, Failure> {
    Ok(Inspection {
        parent: parent.display().to_string(),
        transport: inspect_transport(parent)?,
        legacy: inspect_legacy(parent, model_root)?,
    })
}

fn acquisition_lease(root: &Path) -> PathBuf {
    root.join("acquisition.lock")
}

fn inspect_transport(parent: &Path) -> Result<TransportInspection, Failure> {
    let root = root(parent);
    let present = real_transport_root(parent)?.is_some();
    let marker = if present {
        Marker::read(&root)?
    } else {
        Marker::Missing
    };
    let acquisition_active = present
        && matches!(
            lock_free(&acquisition_lease(&root), false)?,
            LockState::Held
        );
    let (blobs, scopes) = if present {
        inspect_scopes(&root)?
    } else {
        (BlobInspection::default(), Vec::new())
    };
    let repositories = if present {
        inspect_repositories(&root)?
    } else {
        Vec::new()
    };
    let retained_bytes = if present { unique_bytes(&root)? } else { 0 };
    Ok(TransportInspection {
        root: root.display().to_string(),
        present,
        marker: marker.name().to_owned(),
        acquisition_active,
        blobs,
        scopes,
        repositories,
        retained_bytes,
    })
}

/// Content-addressed scopes are keyed by endpoint and repository.
fn valid_scope(name: &str) -> bool {
    name.len() == 64
        && name
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

/// Complete blobs eligible for adoption while the transport lease is held.
pub(crate) fn complete_blobs(root: &Path, scope: &str) -> io::Result<Vec<PathBuf>> {
    let directory = root.join("blobs").join(scope);
    let entries = match fs::symlink_metadata(&directory) {
        Ok(metadata) if metadata.is_dir() => fs::read_dir(directory)?,
        Ok(_) => return Ok(Vec::new()),
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(error) => return Err(error),
    };
    let mut files = Vec::new();
    for entry in entries {
        let entry = entry?;
        if entry.file_name().to_str().is_some_and(valid_key) && entry.file_type()?.is_file() {
            files.push(entry.path());
        }
    }
    Ok(files)
}

fn scopes(root: &Path) -> Result<Vec<(String, PathBuf)>, Failure> {
    let mut scopes = Vec::new();
    let directory = match real_dir_chain(root, &["blobs"])? {
        RealDir::Dir(directory) => directory,
        RealDir::Missing | RealDir::NotDir => return Ok(scopes),
    };
    for entry in fs::read_dir(&directory)? {
        let entry = entry?;
        if !entry_metadata(&entry)?.is_some_and(|metadata| metadata.is_dir()) {
            continue;
        }
        let Some(name) = entry.file_name().to_str().map(str::to_owned) else {
            continue;
        };
        if valid_scope(&name) {
            scopes.push((name, entry.path()));
        }
    }
    scopes.sort_by(|left, right| left.0.cmp(&right.0));
    Ok(scopes)
}

fn inspect_scopes(root: &Path) -> Result<(BlobInspection, Vec<ScopeInspection>), Failure> {
    let mut totals = BlobInspection::default();
    let mut inspected = Vec::new();
    for (scope, directory) in scopes(root)? {
        let blobs = inspect_scope(&directory)?;
        totals.add(&blobs);
        inspected.push(ScopeInspection {
            scope,
            retained_bytes: unique_bytes(&directory)?,
            blobs,
        });
    }
    Ok((totals, inspected))
}

fn inspect_scope(directory: &Path) -> Result<BlobInspection, Failure> {
    let mut blobs = BlobInspection::default();
    for entry in fs::read_dir(directory)? {
        let entry = entry?;
        if !entry.file_type()?.is_file() {
            continue;
        }
        let Some(metadata) = entry_metadata(&entry)? else {
            continue;
        };
        let name = entry.file_name();
        let Some(name) = name.to_str() else {
            blobs.unknown_files += 1;
            continue;
        };
        if name.ends_with(".lock") {
            blobs.lock_files += 1;
            continue;
        }
        let (key, kind) = match quarantine_key(name) {
            Some(key) => (key, TransferKind::Quarantined),
            None => match adopted_key(name) {
                Some(key) => (key, TransferKind::Adopted),
                None => match name.strip_suffix(".part") {
                    Some(key) => (key, TransferKind::Partial),
                    None => (name, TransferKind::Complete),
                },
            },
        };
        if !valid_key(key) {
            blobs.unknown_files += 1;
            continue;
        }
        let active = matches!(
            lock_free(&directory.join(format!("{key}.lock")), false)?,
            LockState::Held
        );
        match kind {
            TransferKind::Complete => {
                blobs.complete_files += 1;
                blobs.complete_bytes += metadata.len();
            }
            TransferKind::Partial => {
                blobs.partial_files += 1;
                blobs.partial_bytes += metadata.len();
            }
            TransferKind::Quarantined => {
                blobs.quarantined_files += 1;
                blobs.quarantined_bytes += metadata.len();
            }
            TransferKind::Adopted => {
                blobs.adopted_files += 1;
                blobs.adopted_bytes += metadata.len();
            }
        }
        if active {
            blobs.active_files += 1;
            blobs.active_bytes += metadata.len();
        }
    }
    Ok(blobs)
}

fn read_ref_commit(path: &Path) -> Option<String> {
    let file = open_regular_nofollow(path).ok().flatten()?;
    if file.metadata().ok()?.len() > MAX_REF_FILE_BYTES {
        return None;
    }
    let mut bytes = Vec::new();
    file.take(MAX_REF_FILE_BYTES + 1)
        .read_to_end(&mut bytes)
        .ok()?;
    if bytes.len() as u64 > MAX_REF_FILE_BYTES {
        return None;
    }
    let text = String::from_utf8(bytes).ok()?;
    let trimmed = text.trim();
    if trimmed.is_empty() || trimmed.len() > 128 {
        return None;
    }
    Some(trimmed.to_owned())
}

fn inspect_repositories(root: &Path) -> Result<Vec<RepositoryInspection>, Failure> {
    let directory = root.join("repos");
    let mut repositories = Vec::new();
    if !is_real_dir(&directory) {
        return Ok(repositories);
    }
    for entry in fs::read_dir(&directory)? {
        let entry = entry?;
        if !entry_metadata(&entry)?.is_some_and(|metadata| metadata.is_dir()) {
            continue;
        }
        let Some(scope) = entry.file_name().to_str().map(str::to_owned) else {
            continue;
        };
        if !valid_scope(&scope) {
            continue;
        }
        for folder in fs::read_dir(entry.path())? {
            let folder = folder?;
            if !entry_metadata(&folder)?.is_some_and(|metadata| metadata.is_dir()) {
                continue;
            }
            let Some(name) = folder.file_name().to_str().map(str::to_owned) else {
                continue;
            };
            let mut refs = Vec::new();
            for (revision, path) in files_with_prefix(&folder.path().join("refs"))?.0 {
                let commit = read_ref_commit(&path);
                refs.push(RefInspection { revision, commit });
            }
            refs.sort_by(|left, right| left.revision.cmp(&right.revision));
            let mut snapshots = Vec::new();
            let snapshot_root = folder.path().join("snapshots");
            if is_real_dir(&snapshot_root) {
                for entry in fs::read_dir(&snapshot_root)? {
                    let entry = entry?;
                    if !entry_metadata(&entry)?.is_some_and(|metadata| metadata.is_dir()) {
                        continue;
                    }
                    let Some(commit) = entry.file_name().to_str().map(str::to_owned) else {
                        continue;
                    };
                    let (files, bytes) = file_usage(&entry.path())?;
                    snapshots.push(SnapshotInspection {
                        commit,
                        files,
                        bytes,
                    });
                }
            }
            snapshots.sort_by(|left, right| left.commit.cmp(&right.commit));
            repositories.push(RepositoryInspection {
                scope: scope.clone(),
                folder: name,
                refs,
                snapshots,
            });
        }
    }
    repositories
        .sort_by(|left, right| (&left.scope, &left.folder).cmp(&(&right.scope, &right.folder)));
    Ok(repositories)
}

fn inspect_legacy(parent: &Path, model_root: &Path) -> Result<LegacyInspection, Failure> {
    let mut legacy = LegacyInspection::default();
    for tree in legacy_trees(parent, model_root)? {
        let active = tree.active()?;
        let usage = tree.usage()?;
        legacy.complete_bytes += usage.complete_bytes;
        legacy.partial_bytes += usage.partial_bytes;
        legacy.active_trees += usize::from(active);
        legacy.trees.push(LegacyTreeInspection {
            path: tree.path.display().to_string(),
            kind: tree.kind.name().to_owned(),
            active,
            complete_files: usage.complete_files,
            complete_bytes: usage.complete_bytes,
            partial_files: usage.partial_files,
            partial_bytes: usage.partial_bytes,
            unknown_files: usage.unknown_files,
        });
    }
    Ok(legacy)
}

/// Reclaim the download transport cache below `parent` and abandoned legacy
/// Hugging Face trees. Active transfers and unknown files are preserved.
pub fn reclaim(parent: &Path, model_root: &Path) -> Result<Reclaimed, Failure> {
    let mut reclaimed = Reclaimed::default();
    let Some(root) = real_transport_root(parent)? else {
        reclaimed.marker = Marker::Missing.name().to_owned();
        let legacy = reclaim_legacy(parent, model_root)?;
        reclaimed.legacy_trees = legacy.legacy_trees;
        reclaimed.legacy_bytes = legacy.legacy_bytes;
        reclaimed.legacy_active = legacy.legacy_active;
        reclaimed.legacy_unknown_trees = legacy.legacy_unknown_trees;
        reclaimed.legacy_unverified = legacy.legacy_unverified;
        return Ok(reclaimed);
    };
    let marker = Marker::read(&root)?;
    reclaimed.present = true;
    reclaimed.marker = marker.name().to_owned();
    // New-root reclamation excludes every acquisition. The lease is held from
    // before repository metadata is removed until the retained-byte pass ends.
    let mut _lease = None;
    if marker == Marker::Valid {
        match lock_free(&acquisition_lease(&root), true)? {
            LockState::Held => reclaimed.acquisition_active = true,
            LockState::Free(lease) => {
                _lease = lease;
                reclaim_repositories(&root, &mut reclaimed)?;
                reclaim_blobs(&root, &mut reclaimed)?;
            }
        }
    }
    reclaimed.retained_bytes = unique_bytes(&root)?;
    drop(_lease);
    let legacy = reclaim_legacy(parent, model_root)?;
    reclaimed.legacy_trees = legacy.legacy_trees;
    reclaimed.legacy_bytes = legacy.legacy_bytes;
    reclaimed.legacy_active = legacy.legacy_active;
    reclaimed.legacy_unknown_trees = legacy.legacy_unknown_trees;
    reclaimed.legacy_unverified = legacy.legacy_unverified;
    Ok(reclaimed)
}

/// Reclaim one successfully installed acquisition's transport copies.
///
/// The acquisition must have released its shared lease first. This pass takes
/// the exclusive lease so it cannot race an active acquisition. When another
/// acquisition holds the lease, the commit is recorded as installed and the
/// next successful cleanup processes it together with its own commit. Only
/// recorded commits' snapshot entries and their complete blobs with no
/// remaining snapshot reference are removed. Installed links stay valid.
pub fn reclaim_installed(
    root: &Path,
    scope: &str,
    folder: &str,
    commit: &str,
) -> Result<Consumed, Failure> {
    let mut consumed = Consumed::default();
    if !is_real_transport_root(root)? || Marker::read(root)? != Marker::Valid {
        return Ok(consumed);
    }
    if !valid_scope(scope) || !valid_component(folder) || !valid_component(commit) {
        return Err("installed transport cleanup names an invalid scope, folder, or commit".into());
    }
    let LockState::Free(_lease) = lock_free(&acquisition_lease(root), true)? else {
        consumed.acquisition_active = true;
        consumed.deferred = record_installed(root, scope, folder, commit)?;
        return Ok(consumed);
    };
    record_installed(root, scope, folder, commit)?;
    #[cfg(unix)]
    let requested_identity = {
        let requested_dir = installed_directory(root, scope, folder);
        let requested_record_path = requested_dir.join(commit);
        fs::symlink_metadata(&requested_dir)
            .ok()
            .and_then(|metadata| stable_identity(&metadata, &requested_dir))
            .zip(
                fs::symlink_metadata(&requested_record_path)
                    .ok()
                    .and_then(|metadata| stable_identity(&metadata, &requested_record_path)),
            )
    };
    let pending = all_recorded_installs(root, &mut consumed.deferred)?;
    // Snapshots can refer to blobs fetched from other repositories. Defer
    // cleanup before touching snapshots when the blob store or a valid scope
    // directory cannot be inspected due to permissions.
    let Some(complete) = collect_complete_blobs_for_reclaim(root)? else {
        consumed.deferred = true;
        return Ok(consumed);
    };
    for (pending_scope, pending_folder, pending_commit) in pending {
        #[cfg(unix)]
        let is_requested = match requested_identity {
            Some(expected_identity) => {
                let pending_dir = installed_directory(root, &pending_scope, &pending_folder);
                let pending_record_path = pending_dir.join(&pending_commit);
                let pending_identity = fs::symlink_metadata(&pending_dir)
                    .ok()
                    .and_then(|metadata| stable_identity(&metadata, &pending_dir))
                    .zip(
                        fs::symlink_metadata(&pending_record_path)
                            .ok()
                            .and_then(|metadata| stable_identity(&metadata, &pending_record_path)),
                    );
                pending_identity == Some(expected_identity)
            }
            None => {
                names_match(&pending_scope, scope)
                    && names_match(&pending_folder, folder)
                    && names_match(&pending_commit, commit)
            }
        };
        // On non-Unix platforms `windows_file_identity` opens files without directory backup
        // semantics, so match the requested install record by case-folded component names.
        #[cfg(not(unix))]
        let is_requested = names_match(&pending_scope, scope)
            && names_match(&pending_folder, folder)
            && names_match(&pending_commit, commit);
        match reclaim_installed_commit(
            root,
            &pending_scope,
            &pending_folder,
            &pending_commit,
            &complete,
            &mut consumed,
            is_requested,
        ) {
            Ok(true) => {
                match clear_recorded_install(root, &pending_scope, &pending_folder, &pending_commit)
                {
                    Ok(()) => {}
                    Err(error) if is_permission_denied(&error) => consumed.deferred = true,
                    Err(error) => return Err(error),
                }
            }
            Ok(false) => consumed.deferred = true,
            Err(error) if !is_requested && is_permission_denied(&error) => {
                consumed.deferred = true;
            }
            Err(error) => return Err(error),
        }
    }
    Ok(consumed)
}

fn installed_directory(root: &Path, scope: &str, folder: &str) -> PathBuf {
    root.join("repos")
        .join(scope)
        .join(folder)
        .join("installed")
}

fn collect_complete_blobs_for_reclaim(root: &Path) -> Result<Option<Vec<PathBuf>>, Failure> {
    let blobs_dir = match real_dir_chain(root, &["blobs"]) {
        Ok(RealDir::Dir(directory)) => directory,
        Ok(RealDir::Missing) => return Ok(Some(Vec::new())),
        Ok(RealDir::NotDir) => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "transport blobs path is not a real directory: {}",
                    root.join("blobs").display()
                ),
            )
            .into());
        }
        Err(error) if error.kind() == io::ErrorKind::PermissionDenied => return Ok(None),
        Err(error) => return Err(error.into()),
    };
    let entries = match fs::read_dir(&blobs_dir) {
        Ok(entries) => entries,
        Err(error) if error.kind() == io::ErrorKind::PermissionDenied => return Ok(None),
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(Some(Vec::new())),
        Err(error) => return Err(error.into()),
    };
    let mut scope_names = Vec::new();
    for entry in entries {
        let entry = match entry {
            Ok(entry) => entry,
            Err(error) if error.kind() == io::ErrorKind::PermissionDenied => return Ok(None),
            Err(error) => return Err(error.into()),
        };
        let Some(name) = entry.file_name().to_str().map(str::to_owned) else {
            continue;
        };
        if !valid_scope(&name) {
            continue;
        }
        match entry_metadata(&entry) {
            Ok(Some(metadata)) if metadata.is_dir() => scope_names.push(name),
            Ok(Some(_)) => continue,
            Ok(None) => continue,
            Err(error) if is_permission_denied(&error) => return Ok(None),
            Err(error) => return Err(error),
        }
    }
    scope_names.sort();
    let mut complete = Vec::new();
    for blob_scope in scope_names {
        match complete_blobs(root, &blob_scope) {
            Ok(paths) => complete.extend(paths),
            Err(error) if error.kind() == io::ErrorKind::PermissionDenied => return Ok(None),
            Err(error) => return Err(error.into()),
        }
    }
    Ok(Some(complete))
}

fn record_installed(root: &Path, scope: &str, folder: &str, commit: &str) -> Result<bool, Failure> {
    let directory = ensure_real_dir_chain(root, &["repos", scope, folder, "installed"])?;
    let path = directory.join(commit);
    if is_matching_install_record(&path, commit).unwrap_or(false) {
        return Ok(true);
    }
    let mut temp = tempfile::NamedTempFile::new_in(&directory)?;
    temp.as_file_mut().write_all(commit.as_bytes())?;
    for _ in 0..8 {
        match temp.persist_noclobber(&path) {
            Ok(_) => return Ok(true),
            Err(error) if error.error.kind() == io::ErrorKind::AlreadyExists => {
                temp = error.file;
                match fs::symlink_metadata(&path) {
                    Ok(metadata) if metadata.is_file() => {}
                    Ok(_) => {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidInput,
                            format!(
                                "install record path is not a regular file: {}",
                                path.display()
                            ),
                        )
                        .into());
                    }
                    // A concurrent cleanup pass can unlink the record between
                    // `persist_noclobber` and `symlink_metadata`; retry creating it.
                    Err(error) if error.kind() == io::ErrorKind::NotFound => continue,
                    Err(error) => return Err(error.into()),
                }
                match is_matching_install_record(&path, commit) {
                    Ok(true) => return Ok(true),
                    Ok(false) => {
                        // Replace a non-matching regular file entry (for example a
                        // hardlinked external file) atomically via rename so the
                        // existing inode is never truncated or modified in place.
                        temp.persist(&path).map_err(|error| error.error)?;
                        return Ok(true);
                    }
                    Err(error) if error.kind() == io::ErrorKind::NotFound => continue,
                    Err(error) => return Err(error.into()),
                }
            }
            Err(error) => return Err(error.error.into()),
        }
    }
    Err(io::Error::other(format!(
        "install record path changed concurrently: {}",
        path.display()
    ))
    .into())
}

fn is_matching_install_record(path: &Path, commit: &str) -> io::Result<bool> {
    let Some(file) = open_regular_nofollow(path)? else {
        return Ok(false);
    };
    let expected = commit.as_bytes();
    if file.metadata()?.len() != expected.len() as u64 {
        return Ok(false);
    }
    let mut bytes = Vec::with_capacity(expected.len() + 1);
    file.take(expected.len() as u64 + 1)
        .read_to_end(&mut bytes)?;
    Ok(bytes == expected)
}

fn all_recorded_installs(
    root: &Path,
    deferred: &mut bool,
) -> Result<Vec<(String, String, String)>, Failure> {
    let mut pending = Vec::new();
    let repos = match real_dir_chain(root, &["repos"]) {
        Ok(RealDir::Dir(repos)) => repos,
        Ok(RealDir::Missing | RealDir::NotDir) => return Ok(pending),
        Err(error) if error.kind() == io::ErrorKind::PermissionDenied => {
            *deferred = true;
            return Ok(pending);
        }
        Err(error) => return Err(error.into()),
    };
    let scope_entries = match fs::read_dir(&repos) {
        Ok(entries) => entries,
        Err(error) if error.kind() == io::ErrorKind::PermissionDenied => {
            *deferred = true;
            return Ok(pending);
        }
        Err(error) => return Err(error.into()),
    };
    for scope_entry in scope_entries {
        let scope_entry = match scope_entry {
            Ok(entry) => entry,
            Err(error) if error.kind() == io::ErrorKind::PermissionDenied => {
                *deferred = true;
                continue;
            }
            Err(error) => return Err(error.into()),
        };
        let scope_is_dir = match entry_metadata(&scope_entry) {
            Ok(metadata) => metadata.is_some_and(|metadata| metadata.is_dir()),
            Err(error) if is_permission_denied(&error) => {
                *deferred = true;
                continue;
            }
            Err(error) => return Err(error),
        };
        if !scope_is_dir {
            continue;
        }
        let Some(scope) = scope_entry.file_name().to_str().map(str::to_owned) else {
            continue;
        };
        if !valid_scope(&scope) {
            continue;
        }
        let folder_entries = match fs::read_dir(scope_entry.path()) {
            Ok(entries) => entries,
            Err(error) if error.kind() == io::ErrorKind::PermissionDenied => {
                *deferred = true;
                continue;
            }
            Err(error) if error.kind() == io::ErrorKind::NotFound => continue,
            Err(error) => return Err(error.into()),
        };
        for folder_entry in folder_entries {
            let folder_entry = match folder_entry {
                Ok(entry) => entry,
                Err(error) if error.kind() == io::ErrorKind::PermissionDenied => {
                    *deferred = true;
                    continue;
                }
                Err(error) => return Err(error.into()),
            };
            let folder_is_dir = match entry_metadata(&folder_entry) {
                Ok(metadata) => metadata.is_some_and(|metadata| metadata.is_dir()),
                Err(error) if is_permission_denied(&error) => {
                    *deferred = true;
                    continue;
                }
                Err(error) => return Err(error),
            };
            if !folder_is_dir {
                continue;
            }
            let Some(folder) = folder_entry.file_name().to_str().map(str::to_owned) else {
                continue;
            };
            if !valid_component(&folder) {
                continue;
            }
            let installed_dir = installed_directory(root, &scope, &folder);
            match fs::symlink_metadata(&installed_dir) {
                Ok(metadata) if metadata.is_dir() => {}
                Ok(_) => continue,
                Err(error) if error.kind() == io::ErrorKind::NotFound => continue,
                Err(error) if error.kind() == io::ErrorKind::PermissionDenied => {
                    *deferred = true;
                    continue;
                }
                Err(error) => return Err(error.into()),
            }
            let entries = match fs::read_dir(&installed_dir) {
                Ok(entries) => entries,
                Err(error) if error.kind() == io::ErrorKind::PermissionDenied => {
                    *deferred = true;
                    continue;
                }
                Err(error) if error.kind() == io::ErrorKind::NotFound => continue,
                Err(error) => return Err(error.into()),
            };
            for entry in entries {
                let entry = match entry {
                    Ok(entry) => entry,
                    Err(error) if error.kind() == io::ErrorKind::PermissionDenied => {
                        *deferred = true;
                        continue;
                    }
                    Err(error) => return Err(error.into()),
                };
                let is_file = match entry.file_type() {
                    Ok(file_type) => file_type.is_file(),
                    Err(error) if error.kind() == io::ErrorKind::PermissionDenied => {
                        *deferred = true;
                        continue;
                    }
                    Err(error) if error.kind() == io::ErrorKind::NotFound => continue,
                    Err(error) => return Err(error.into()),
                };
                if !is_file {
                    continue;
                }
                let Some(commit) = entry.file_name().to_str().map(str::to_owned) else {
                    continue;
                };
                if !valid_component(&commit) {
                    continue;
                }
                match is_matching_install_record(&entry.path(), &commit) {
                    Ok(true) => {}
                    Ok(false) => continue,
                    Err(error) if error.kind() == io::ErrorKind::PermissionDenied => {
                        *deferred = true;
                        continue;
                    }
                    Err(error) if error.kind() == io::ErrorKind::NotFound => continue,
                    Err(error) => return Err(error.into()),
                }
                pending.push((scope.clone(), folder.clone(), commit));
            }
        }
    }
    pending.sort();
    Ok(pending)
}

fn clear_recorded_install(
    root: &Path,
    scope: &str,
    folder: &str,
    commit: &str,
) -> Result<(), Failure> {
    let directory = match real_dir_chain(root, &["repos", scope, folder, "installed"])? {
        RealDir::Dir(directory) => directory,
        RealDir::Missing | RealDir::NotDir => return Ok(()),
    };
    let path = directory.join(commit);
    match fs::symlink_metadata(&path) {
        Ok(metadata) if metadata.is_file() => {}
        Ok(_) => return Ok(()),
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(error) => return Err(error.into()),
    }
    match fs::remove_file(&path) {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error.into()),
    }
}

struct SnapshotInode {
    links: u64,
    sample_path: PathBuf,
}

fn reclaim_installed_commit(
    root: &Path,
    scope: &str,
    folder: &str,
    commit: &str,
    complete: &[PathBuf],
    consumed: &mut Consumed,
    fail_on_remaining_scan_permission_denied: bool,
) -> Result<bool, Failure> {
    let snapshots_dir = match real_dir_chain(root, &["repos", scope, folder, "snapshots"]) {
        Ok(RealDir::Dir(directory)) => directory,
        Ok(RealDir::Missing | RealDir::NotDir) => return Ok(true),
        Err(error) if error.kind() == io::ErrorKind::PermissionDenied => return Ok(false),
        Err(error) => return Err(error.into()),
    };
    let snapshots = snapshots_dir.join(commit);
    match fs::symlink_metadata(&snapshots) {
        Ok(metadata) if metadata.is_dir() => {}
        Ok(_) => return Ok(true),
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(true),
        Err(error) if error.kind() == io::ErrorKind::PermissionDenied => return Ok(false),
        Err(error) => return Err(error.into()),
    }
    let mut installed = HashMap::new();
    match snapshot_inodes_with_samples(&snapshots, &mut installed) {
        Ok(()) => {}
        Err(error) if is_permission_denied(&error) => return Ok(false),
        Err(error) => return Err(error),
    }
    let mut remaining = None;
    let mut locked_blob = false;
    for path in complete {
        let metadata = match fs::symlink_metadata(path) {
            Ok(metadata) if metadata.is_file() => metadata,
            Ok(_) => continue,
            Err(error) if error.kind() == io::ErrorKind::NotFound => continue,
            Err(error) => return Err(error.into()),
        };
        let Some((id, links)) = identity_and_links(&metadata, path) else {
            return Err(format!("cannot identify transport blob {}", path.display()).into());
        };
        let Some(snapshot_info) = installed.get(&id) else {
            continue;
        };
        let shared = links > snapshot_info.links + 1;
        if shared {
            if remaining.is_none() {
                match remaining_snapshot_inodes(root, &snapshots) {
                    Ok(inodes) => remaining = Some(inodes),
                    Err(error)
                        if !fail_on_remaining_scan_permission_denied
                            && is_permission_denied(&error) =>
                    {
                        return Ok(false);
                    }
                    Err(error) => return Err(error),
                }
            }
            if remaining
                .as_ref()
                .is_some_and(|inodes| inodes.contains_key(&id))
            {
                continue;
            }
        }
        let lock = path.with_extension("lock");
        let LockState::Free(_holding) = lock_free(&lock, true)? else {
            locked_blob = true;
            continue;
        };
        match remove_file(path) {
            Ok(()) => {}
            Err(error) if error.kind() == io::ErrorKind::NotFound => continue,
            Err(error) => return Err(error.into()),
        }
        consumed.complete_files += 1;
    }
    // Keep the snapshot as a retry record until fallible scans and blob
    // unlinks are done. The snapshot's hardlinks keep its files usable.
    if locked_blob {
        return Ok(false);
    }
    // Compute freed bytes from live link counts immediately before removing the
    // snapshot so bytes freed by blobs unlinked on an earlier deferred attempt
    // are still accounted for when the final snapshot link is removed.
    let mut released_bytes = 0u64;
    for (&id, info) in &installed {
        let metadata = match fs::symlink_metadata(&info.sample_path) {
            Ok(metadata) if metadata.is_file() => metadata,
            Ok(_) => continue,
            Err(error) if error.kind() == io::ErrorKind::NotFound => continue,
            Err(error) => return Err(error.into()),
        };
        let Some((current_id, current_links)) = identity_and_links(&metadata, &info.sample_path)
        else {
            return Err(format!(
                "cannot identify transport snapshot file {}",
                info.sample_path.display()
            )
            .into());
        };
        if current_id == id && current_links == info.links {
            released_bytes += metadata.len();
        }
    }
    let files = count_files(&snapshots)?;
    match remove_snapshot_tree(&snapshots) {
        Ok(()) => {
            consumed.snapshot_files += files;
            consumed.complete_bytes += released_bytes;
        }
        Err(error) if error.kind() == io::ErrorKind::NotFound => {}
        Err(error) => return Err(error.into()),
    }
    Ok(true)
}

fn valid_component(name: &str) -> bool {
    if name.is_empty()
        || name == "."
        || name == ".."
        || name.ends_with('.')
        || name.ends_with(' ')
        || name.chars().any(|ch| {
            ch.is_control() || matches!(ch, '/' | '\\' | ':' | '<' | '>' | '"' | '|' | '?' | '*')
        })
    {
        return false;
    }
    let stem = name.split('.').next().unwrap_or(name).trim_end_matches(' ');
    if matches!(
        stem.to_ascii_uppercase().as_str(),
        "CON"
            | "CONIN$"
            | "CONOUT$"
            | "PRN"
            | "AUX"
            | "NUL"
            | "COM1"
            | "COM2"
            | "COM3"
            | "COM4"
            | "COM5"
            | "COM6"
            | "COM7"
            | "COM8"
            | "COM9"
            | "COM\u{00b9}"
            | "COM\u{00b2}"
            | "COM\u{00b3}"
            | "LPT1"
            | "LPT2"
            | "LPT3"
            | "LPT4"
            | "LPT5"
            | "LPT6"
            | "LPT7"
            | "LPT8"
            | "LPT9"
            | "LPT\u{00b9}"
            | "LPT\u{00b2}"
            | "LPT\u{00b3}"
    ) {
        return false;
    }
    let mut components = Path::new(name).components();
    matches!(
        (components.next(), components.next()),
        (Some(Component::Normal(component)), None) if component == name
    )
}

fn walk_snapshot_inodes(
    path: &Path,
    excluded: Option<&Path>,
    visit: &mut impl FnMut((u64, u64), PathBuf),
) -> Result<(), Failure> {
    for entry in fs::read_dir(path)? {
        let entry = entry?;
        let entry_path = entry.path();
        if excluded.is_some_and(|excluded| entry_path == excluded) {
            continue;
        }
        let file_type = entry.file_type()?;
        if file_type.is_dir() {
            walk_snapshot_inodes(&entry_path, excluded, visit)?;
        } else if file_type.is_file() {
            let metadata = entry.metadata()?;
            let id = stable_identity(&metadata, &entry_path)
                .ok_or_else(|| io::Error::other("cannot identify transport snapshot file"))?;
            visit(id, entry_path);
        }
    }
    Ok(())
}

fn snapshot_inodes_with_samples(
    path: &Path,
    identities: &mut HashMap<(u64, u64), SnapshotInode>,
) -> Result<(), Failure> {
    walk_snapshot_inodes(path, None, &mut |id, sample_path| {
        identities
            .entry(id)
            .and_modify(|info| info.links += 1)
            .or_insert_with(|| SnapshotInode {
                links: 1,
                sample_path,
            });
    })
}

fn snapshot_inodes(
    path: &Path,
    excluded: Option<&Path>,
    identities: &mut HashMap<(u64, u64), u64>,
) -> Result<(), Failure> {
    walk_snapshot_inodes(path, excluded, &mut |id, _| {
        *identities.entry(id).or_default() += 1;
    })
}

fn remaining_snapshot_inodes(
    root: &Path,
    excluded: &Path,
) -> Result<HashMap<(u64, u64), u64>, Failure> {
    let mut remaining = HashMap::new();
    let repos = match real_dir_chain(root, &["repos"])? {
        RealDir::Dir(repos) => repos,
        RealDir::Missing => return Ok(remaining),
        RealDir::NotDir => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "transport repos path is not a real directory: {}",
                    root.display()
                ),
            )
            .into());
        }
    };
    for scope in fs::read_dir(&repos)? {
        let scope = scope?;
        if !scope.file_name().to_str().is_some_and(valid_scope) || !scope.file_type()?.is_dir() {
            continue;
        }
        for folder in fs::read_dir(scope.path())? {
            let folder = folder?;
            if !folder.file_type()?.is_dir() {
                continue;
            }
            let snapshots = folder.path().join("snapshots");
            match fs::symlink_metadata(&snapshots) {
                Ok(metadata) if metadata.is_dir() => {
                    snapshot_inodes(&snapshots, Some(excluded), &mut remaining)?
                }
                Ok(_) => {}
                Err(error) if error.kind() == io::ErrorKind::NotFound => {}
                Err(error) => return Err(error.into()),
            }
        }
    }
    Ok(remaining)
}

fn remove_snapshot_tree(path: &Path) -> io::Result<()> {
    // A hardlink shares the read-only attribute on Windows. Unlink these
    // files individually before removing the directories.
    #[cfg(windows)]
    if fs::symlink_metadata(path)?.is_dir() {
        for (_, file) in files_with_prefix(path)?.0 {
            let metadata = fs::symlink_metadata(&file)?;
            if metadata.is_file() && metadata.permissions().readonly() {
                remove_file(&file)?;
            }
        }
    }
    fs::remove_dir_all(path)
}

#[cfg(unix)]
fn identity_and_links(metadata: &fs::Metadata, path: &Path) -> Option<((u64, u64), u64)> {
    use std::os::unix::fs::MetadataExt;
    Some((identity(metadata, path), metadata.nlink()))
}

#[cfg(windows)]
fn identity_and_links(_metadata: &fs::Metadata, path: &Path) -> Option<((u64, u64), u64)> {
    windows_file_identity(path)
}

fn reclaim_repositories(root: &Path, reclaimed: &mut Reclaimed) -> Result<(), Failure> {
    let directory = root.join("repos");
    if !is_real_dir(&directory) {
        return Ok(());
    }
    for scope in fs::read_dir(&directory)? {
        let scope = scope?;
        if !entry_metadata(&scope)?.is_some_and(|metadata| metadata.is_dir()) {
            continue;
        }
        let Some(name) = scope.file_name().to_str().map(str::to_owned) else {
            continue;
        };
        if !valid_scope(&name) {
            continue;
        }
        for folder in fs::read_dir(scope.path())? {
            let folder = folder?;
            if !entry_metadata(&folder)?.is_some_and(|metadata| metadata.is_dir()) {
                continue;
            }
            let path = folder.path();
            let refs_dir = path.join("refs");
            let snapshots_dir = path.join("snapshots");
            if is_real_dir(&refs_dir) {
                reclaimed.repository_refs += count_files(&refs_dir)?;
            }
            if is_real_dir(&snapshots_dir) {
                reclaimed.snapshot_files += count_files(&snapshots_dir)?;
            }
            for name in ["refs", "snapshots", "installed"] {
                let child = path.join(name);
                if !is_real_dir(&child) {
                    continue;
                }
                match remove_snapshot_tree(&child) {
                    Ok(()) => {}
                    Err(error) if error.kind() == io::ErrorKind::NotFound => {}
                    Err(error) => return Err(error.into()),
                }
            }
        }
    }
    Ok(())
}

fn reclaim_blobs(root: &Path, reclaimed: &mut Reclaimed) -> Result<(), Failure> {
    for (scope, directory) in scopes(root)? {
        for entry in fs::read_dir(&directory)? {
            let entry = entry?;
            if !entry.file_type()?.is_file() {
                continue;
            }
            let Some(metadata) = entry_metadata(&entry)? else {
                continue;
            };
            let name = entry.file_name();
            let Some(name) = name.to_str() else {
                continue;
            };
            if name.ends_with(".lock") {
                continue;
            }
            let (key, kind) = match quarantine_key(name) {
                Some(key) => (key, TransferKind::Quarantined),
                None => match adopted_key(name) {
                    Some(key) => (key, TransferKind::Adopted),
                    None => match name.strip_suffix(".part") {
                        Some(key) => (key, TransferKind::Partial),
                        None => (name, TransferKind::Complete),
                    },
                },
            };
            if !valid_key(key) {
                continue;
            }
            let lock = directory.join(format!("{key}.lock"));
            let LockState::Free(_holding) = lock_free(&lock, true)? else {
                reclaimed.active_files += 1;
                reclaimed.active_bytes += metadata.len();
                continue;
            };
            match remove_file(&entry.path()) {
                Ok(()) => {}
                Err(error) if error.kind() == io::ErrorKind::NotFound => continue,
                Err(error) => return Err(error.into()),
            }
            match kind {
                TransferKind::Complete => {
                    reclaimed.complete_files += 1;
                    reclaimed.complete_bytes += metadata.len();
                }
                TransferKind::Partial => {
                    reclaimed.partial_files += 1;
                    reclaimed.partial_bytes += metadata.len();
                }
                TransferKind::Quarantined => {
                    reclaimed.quarantined_files += 1;
                    reclaimed.quarantined_bytes += metadata.len();
                }
                TransferKind::Adopted => {
                    reclaimed.adopted_files += 1;
                    reclaimed.adopted_bytes += metadata.len();
                }
            }
        }
        let inspection = inspect_scope(&directory)?;
        reclaimed.retained.push(RetainedScope {
            scope,
            retained_bytes: unique_bytes(&directory)?,
            active_files: inspection.active_files,
            active_bytes: inspection.active_bytes,
        });
    }
    Ok(())
}

fn reclaim_legacy(parent: &Path, model_root: &Path) -> Result<Reclaimed, Failure> {
    let mut reclaimed = Reclaimed::default();
    for tree in legacy_trees(parent, model_root)? {
        let access = tree.acquire()?;
        let guards = match access {
            LegacyAccess::Active => {
                reclaimed.legacy_active += 1;
                continue;
            }
            LegacyAccess::Unverified => {
                reclaimed.legacy_unverified += 1;
                continue;
            }
            LegacyAccess::Gone => continue,
            LegacyAccess::Held { _lease, _locks } => (_lease, _locks),
        };
        let usage = tree.usage()?;
        if usage.unknown_files > 0 {
            reclaimed.legacy_unknown_trees += 1;
            continue;
        }
        match fs::remove_dir_all(&tree.path) {
            Ok(()) => {}
            Err(error) if error.kind() == io::ErrorKind::NotFound => continue,
            Err(error) => return Err(error.into()),
        }
        reclaimed.legacy_bytes += usage.bytes;
        reclaimed.legacy_trees += 1;
        drop(guards);
    }
    Ok(reclaimed)
}

#[derive(Clone, Copy)]
enum TreeKind {
    CacheStaging,
    ExplicitStaging,
}

impl TreeKind {
    fn name(self) -> &'static str {
        match self {
            Self::CacheStaging => "cache_staging",
            Self::ExplicitStaging => "explicit_staging",
        }
    }
}

struct LegacyTree {
    path: PathBuf,
    kind: TreeKind,
    lock: Option<PathBuf>,
}

/// Liveness result for one legacy tree that reclamation can act on.
enum LegacyAccess {
    /// Every applicable lock is held by this pass; the tree can be removed before
    /// the guards are dropped.
    Held {
        _lease: crate::file_lock::FileLock,
        _locks: Vec<crate::file_lock::FileLock>,
    },
    /// A staging lease or transfer lock is held by another process.
    Active,
    /// Safe inactivity cannot be established, so the tree is preserved.
    Unverified,
    /// The tree disappeared before this pass acquired its lease.
    Gone,
}

impl LegacyTree {
    /// Read-only liveness probe used by inspection.
    fn active(&self) -> Result<bool, Failure> {
        if let Some(lock) = &self.lock
            && matches!(lock_free(lock, false)?, LockState::Held)
        {
            return Ok(true);
        }
        for lock in lock_files(&self.path)? {
            if matches!(lock_free(&lock, false)?, LockState::Held) {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Acquire every lock that establishes this tree's inactivity and keep them
    /// held until the caller finishes deleting it.
    ///
    /// A cache staging tree has an operation lease that no new writer can take
    /// while it is held. An explicit legacy directory has only per-file locks,
    /// and an old writer can create a new lock at any time, so its inactivity
    /// cannot be established and it is never reclaimed.
    fn acquire(&self) -> Result<LegacyAccess, Failure> {
        if !is_real_dir(&self.path) {
            return Ok(LegacyAccess::Gone);
        }
        let Some(lease) = &self.lock else {
            return Ok(LegacyAccess::Unverified);
        };
        // The lease inode is stable and exists for the whole staging transaction.
        // Creating a missing one establishes inactivity against any future writer
        // that would use the same transaction token.
        let lease = match lock_free(lease, true)? {
            LockState::Free(Some(lease)) => lease,
            LockState::Free(None) => return Ok(LegacyAccess::Unverified),
            LockState::Held => return Ok(LegacyAccess::Active),
        };
        let mut locks = Vec::new();
        let mut held = std::collections::HashSet::new();
        for lock in lock_files(&self.path)? {
            if !held.insert(lock.clone()) {
                continue;
            }
            match lock_free(&lock, false)? {
                LockState::Free(Some(file)) => locks.push(file),
                LockState::Free(None) => {}
                LockState::Held => return Ok(LegacyAccess::Active),
            }
        }
        // The lease prevents another staging transaction from starting, but a
        // lock file that appeared while this pass was scanning is still probed.
        for lock in lock_files(&self.path)? {
            if !held.insert(lock.clone()) {
                continue;
            }
            match lock_free(&lock, false)? {
                LockState::Free(Some(file)) => locks.push(file),
                LockState::Free(None) => {}
                LockState::Held => return Ok(LegacyAccess::Active),
            }
        }
        Ok(LegacyAccess::Held {
            _lease: lease,
            _locks: locks,
        })
    }

    fn usage(&self) -> Result<TreeUsage, Failure> {
        legacy_usage(&self.path)
    }
}

fn legacy_trees(parent: &Path, model_root: &Path) -> Result<Vec<LegacyTree>, Failure> {
    let mut trees = Vec::new();
    if parent.is_dir() {
        for entry in fs::read_dir(parent)? {
            let entry = entry?;
            let Some(name) = entry.file_name().to_str().map(str::to_owned) else {
                continue;
            };
            if name.starts_with(LEGACY_PREFIX)
                && entry_metadata(&entry)?.is_some_and(|metadata| metadata.is_dir())
            {
                trees.push(LegacyTree {
                    path: entry.path(),
                    kind: TreeKind::ExplicitStaging,
                    lock: None,
                });
            }
        }
    }
    let staging = model_root.join("staging/trees");
    if staging.is_dir() {
        for entry in fs::read_dir(&staging)? {
            let entry = entry?;
            if !entry_metadata(&entry)?.is_some_and(|metadata| metadata.is_dir())
                || !is_legacy_hub_transport(&entry.path())
            {
                continue;
            }
            let Some(token) = entry.file_name().to_str().map(str::to_owned) else {
                continue;
            };
            trees.push(LegacyTree {
                path: entry.path(),
                kind: TreeKind::CacheStaging,
                lock: Some(
                    model_root
                        .join("locks/staging")
                        .join(format!("{token}.lock")),
                ),
            });
        }
    }
    trees.sort_by(|left, right| left.path.cmp(&right.path));
    Ok(trees)
}

enum LockState {
    /// No transfer holds the lock. The lock guard keeps the exclusive lock while it
    /// stays alive, so reclamation holds it until the guarded file is removed.
    Free(Option<crate::file_lock::FileLock>),
    Held,
}

/// Probe the exclusive transfer lock at `path`.
///
/// Inspection passes `create = false` and treats a missing lock inode as free.
/// Reclamation passes `create = true` and keeps the returned lock until the
/// guarded file is gone.
fn lock_free(path: &Path, create: bool) -> Result<LockState, Failure> {
    let file = match crate::file_lock::open_lock_file(path, create) {
        Ok(file) => file,
        Err(error) if error.kind() == io::ErrorKind::NotFound => {
            return Ok(LockState::Free(None));
        }
        Err(error) => return Err(error.into()),
    };
    match crate::file_lock::FileLock::try_exclusive_file(file)? {
        Some(lock) => Ok(LockState::Free(Some(lock))),
        None => Ok(LockState::Held),
    }
}

/// Metadata for a directory entry that another pass may have removed.
fn entry_metadata(entry: &fs::DirEntry) -> Result<Option<fs::Metadata>, Failure> {
    match entry.metadata() {
        Ok(metadata) => Ok(Some(metadata)),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(error.into()),
    }
}

#[derive(Clone, Copy)]
enum TransferKind {
    Complete,
    Partial,
    Quarantined,
    Adopted,
}

fn transient_key<'a>(name: &'a str, marker: &str) -> Option<&'a str> {
    let rest = name.strip_prefix('.')?;
    let (key, suffix) = rest.split_once(marker)?;
    let (process, count) = suffix.split_once('-')?;
    if key.is_empty()
        || !valid_key(key)
        || process.is_empty()
        || count.is_empty()
        || !process.bytes().all(|byte| byte.is_ascii_digit())
        || !count.bytes().all(|byte| byte.is_ascii_digit())
    {
        return None;
    }
    Some(key)
}

/// Quarantined suspect bytes are Flare-owned files named
/// `.<key>.part.corrupt-<pid>-<n>`.
fn quarantine_key(name: &str) -> Option<&str> {
    transient_key(name, ".part.corrupt-")
}

/// A transient adoption copy is named `.<key>.adopt-<pid>-<n>` and exists only
/// while `<key>.lock` is held; a crash can leave one behind.
fn adopted_key(name: &str) -> Option<&str> {
    transient_key(name, ".adopt-")
}

fn valid_key(key: &str) -> bool {
    !key.is_empty()
        && key
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || byte == b'-' || byte == b'_')
}

fn lock_files(tree: &Path) -> Result<Vec<PathBuf>, Failure> {
    let mut locks = Vec::new();
    let mut stack = vec![tree.to_path_buf()];
    while let Some(directory) = stack.pop() {
        let entries = match fs::read_dir(&directory) {
            Ok(entries) => entries,
            Err(error) if error.kind() == io::ErrorKind::NotFound => continue,
            Err(error) => return Err(error.into()),
        };
        for entry in entries {
            let entry = entry?;
            let file_type = entry.file_type()?;
            if file_type.is_dir() {
                stack.push(entry.path());
            } else if file_type.is_file() {
                let name = entry.file_name();
                let Some(name) = name.to_str() else {
                    continue;
                };
                if name.ends_with(".lock") || name.ends_with(".flare.lock") {
                    locks.push(entry.path());
                }
            }
        }
    }
    locks.sort();
    Ok(locks)
}

#[derive(Default)]
struct TreeUsage {
    complete_files: usize,
    complete_bytes: u64,
    partial_files: usize,
    partial_bytes: u64,
    unknown_files: usize,
    bytes: u64,
}

enum LegacyEntryKind {
    Blob,
    Metadata,
    Unknown,
}

// Rejecting single-segment `---` and case-insensitive `.git` suffixes is an
// intentional conservative legacy-GC guard beyond `is_valid_repository_id`.
fn valid_legacy_repo_segment(segment: &str) -> bool {
    !segment.is_empty()
        && segment.len() <= 128
        && !segment.starts_with(['-', '.'])
        && !segment.ends_with(['-', '.'])
        && !segment.contains("..")
        && !segment.contains("---")
        && segment
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.'))
}

fn ends_with_git_suffix(name: &str) -> bool {
    name.len() >= 4 && name.as_bytes()[name.len() - 4..].eq_ignore_ascii_case(b".git")
}

fn is_legacy_repo_dir(name: &str) -> bool {
    let Some(rest) = name
        .strip_prefix("models--")
        .or_else(|| name.strip_prefix("datasets--"))
        .or_else(|| name.strip_prefix("spaces--"))
    else {
        return false;
    };
    if valid_legacy_repo_segment(rest) && !ends_with_git_suffix(rest) {
        return true;
    }
    rest.match_indices("--").any(|(index, _)| {
        let owner = &rest[..index];
        let repo = &rest[index + 2..];
        !ends_with_git_suffix(repo)
            && flare_helios::core::schema::is_valid_repository_id(&format!("{owner}/{repo}"))
    })
}

fn classify_legacy_relative(relative: &Path) -> LegacyEntryKind {
    if relative
        .components()
        .any(|component| !matches!(component, Component::Normal(part) if part.to_str().is_some()))
    {
        return LegacyEntryKind::Unknown;
    }
    let mut parts = relative.components().map(|component| match component {
        Component::Normal(part) => part.to_str(),
        _ => None,
    });
    let Some(Some(first)) = parts.next() else {
        return LegacyEntryKind::Unknown;
    };
    let Some(Some(second)) = parts.next() else {
        return LegacyEntryKind::Unknown;
    };
    let third = parts.next();
    let fourth = parts.next();
    match (first, second, third, fourth) {
        ("blobs", _, None, None) => LegacyEntryKind::Blob,
        ("refs", _, _, _) => LegacyEntryKind::Metadata,
        ("snapshots", _, Some(Some(_)), _) => LegacyEntryKind::Metadata,
        (repo, "blobs", Some(Some(_)), None) if is_legacy_repo_dir(repo) => LegacyEntryKind::Blob,
        (repo, "refs", Some(Some(_)), _) if is_legacy_repo_dir(repo) => LegacyEntryKind::Metadata,
        (repo, "snapshots", Some(Some(_)), Some(Some(_))) if is_legacy_repo_dir(repo) => {
            LegacyEntryKind::Metadata
        }
        _ => LegacyEntryKind::Unknown,
    }
}

fn legacy_usage(tree: &Path) -> Result<TreeUsage, Failure> {
    let mut usage = TreeUsage::default();
    let mut seen_bytes = HashSet::new();
    let mut seen_complete = HashSet::new();
    let mut seen_partial: HashMap<(u64, u64), u64> = HashMap::new();
    let mut stack = vec![tree.to_path_buf()];
    while let Some(directory) = stack.pop() {
        let entries = match fs::read_dir(&directory) {
            Ok(entries) => entries,
            Err(error) if error.kind() == io::ErrorKind::NotFound => continue,
            Err(error) => return Err(error.into()),
        };
        for entry in entries {
            let entry = entry?;
            let file_type = entry.file_type()?;
            if file_type.is_dir() {
                stack.push(entry.path());
                continue;
            }
            let path = entry.path();
            let relative = path.strip_prefix(tree).unwrap_or(&path);
            if !file_type.is_file() {
                if !file_type.is_symlink()
                    || !matches!(
                        classify_legacy_relative(relative),
                        LegacyEntryKind::Metadata
                    )
                {
                    usage.unknown_files += 1;
                }
                continue;
            }
            let metadata = fs::symlink_metadata(&path)?;
            let name = entry.file_name();
            let Some(name) = name.to_str() else {
                usage.unknown_files += 1;
                continue;
            };
            let kind = classify_legacy_relative(relative);
            if name.ends_with(".lock") && matches!(kind, LegacyEntryKind::Blob) {
                continue;
            }
            let file_id = identity(&metadata, &path);
            if seen_bytes.insert(file_id) {
                usage.bytes += metadata.len();
            }
            match kind {
                LegacyEntryKind::Blob => {
                    if name.ends_with(".part") {
                        if !seen_complete.contains(&file_id)
                            && let std::collections::hash_map::Entry::Vacant(slot) =
                                seen_partial.entry(file_id)
                        {
                            slot.insert(metadata.len());
                            usage.partial_files += 1;
                            usage.partial_bytes += metadata.len();
                        }
                    } else if seen_complete.insert(file_id) {
                        if let Some(partial_bytes) = seen_partial.remove(&file_id) {
                            usage.partial_files -= 1;
                            usage.partial_bytes -= partial_bytes;
                        }
                        usage.complete_files += 1;
                        usage.complete_bytes += metadata.len();
                    }
                }
                LegacyEntryKind::Metadata => {}
                LegacyEntryKind::Unknown => {
                    usage.unknown_files += 1;
                }
            }
        }
    }
    Ok(usage)
}

fn files_with_prefix(directory: &Path) -> io::Result<(Vec<(String, PathBuf)>, usize)> {
    let mut found = Vec::new();
    let mut count = 0;
    if !is_real_dir(directory) {
        return Ok((found, count));
    }
    let mut stack = vec![directory.to_path_buf()];
    while let Some(current) = stack.pop() {
        let entries = match fs::read_dir(&current) {
            Ok(entries) => entries,
            Err(error) if error.kind() == io::ErrorKind::NotFound => continue,
            Err(error) => return Err(error),
        };
        for entry in entries {
            let entry = entry?;
            let file_type = entry.file_type()?;
            if file_type.is_dir() {
                stack.push(entry.path());
                continue;
            }
            if !file_type.is_file() && !file_type.is_symlink() {
                continue;
            }
            count += 1;
            let relative = entry
                .path()
                .strip_prefix(directory)
                .unwrap_or(&entry.path())
                .to_string_lossy()
                .replace('\\', "/");
            found.push((relative, entry.path()));
        }
    }
    found.sort_by(|left, right| left.0.cmp(&right.0));
    Ok((found, count))
}

fn file_usage(path: &Path) -> Result<(usize, u64), Failure> {
    let (files, _) = files_with_prefix(path)?;
    let mut see = HashSet::new();
    let mut bytes = 0;
    for (_, path) in files {
        let metadata = match fs::symlink_metadata(&path) {
            Ok(metadata) => metadata,
            Err(error) if error.kind() == io::ErrorKind::NotFound => continue,
            Err(error) => return Err(error.into()),
        };
        if !metadata.is_file() {
            continue;
        }
        if see.insert(identity(&metadata, &path)) {
            bytes += metadata.len();
        }
    }
    Ok((count_files(path)?, bytes))
}

fn count_files(path: &Path) -> Result<usize, Failure> {
    if !is_real_dir(path) {
        return Ok(0);
    }
    let mut count = 0;
    let mut stack = vec![path.to_path_buf()];
    while let Some(current) = stack.pop() {
        let entries = match fs::read_dir(&current) {
            Ok(entries) => entries,
            Err(error) if error.kind() == io::ErrorKind::NotFound => continue,
            Err(error) => return Err(error.into()),
        };
        for entry in entries {
            let entry = entry?;
            let file_type = entry.file_type()?;
            if file_type.is_dir() {
                stack.push(entry.path());
            } else {
                count += 1;
            }
        }
    }
    Ok(count)
}

fn unique_bytes(path: &Path) -> Result<u64, Failure> {
    let (files, _) = files_with_prefix(path)?;
    let mut seen = HashSet::new();
    let mut bytes = 0;
    for (_, path) in files {
        let metadata = match fs::symlink_metadata(&path) {
            Ok(metadata) => metadata,
            Err(error) if error.kind() == io::ErrorKind::NotFound => continue,
            Err(error) => return Err(error.into()),
        };
        if metadata.is_file() && seen.insert(identity(&metadata, &path)) {
            bytes += metadata.len();
        }
    }
    Ok(bytes)
}

#[cfg(unix)]
fn identity(metadata: &fs::Metadata, _path: &Path) -> (u64, u64) {
    use std::os::unix::fs::MetadataExt;
    (metadata.dev(), metadata.ino())
}

#[cfg(unix)]
fn stable_identity(metadata: &fs::Metadata, path: &Path) -> Option<(u64, u64)> {
    Some(identity(metadata, path))
}

#[cfg(windows)]
fn stable_identity(_metadata: &fs::Metadata, path: &Path) -> Option<(u64, u64)> {
    windows_file_identity(path).map(|(identity, _)| identity)
}

#[cfg(windows)]
fn identity(metadata: &fs::Metadata, path: &Path) -> (u64, u64) {
    if let Some(identity) = stable_identity(metadata, path) {
        return identity;
    }
    // An unreadable identity cannot establish that two paths share an object.
    use std::collections::hash_map::DefaultHasher;
    use std::hash::{Hash, Hasher};
    let mut hasher = DefaultHasher::new();
    path.hash(&mut hasher);
    (u64::MAX, hasher.finish())
}

#[cfg(windows)]
use crate::windows::file_identity as windows_file_identity;

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    fn hold(path: &Path) -> crate::file_lock::FileLock {
        crate::file_lock::FileLock::try_exclusive(path)
            .unwrap()
            .expect("test lock should be free")
    }

    fn hold_shared(path: &Path) -> crate::file_lock::FileLock {
        crate::file_lock::FileLock::try_shared(path)
            .unwrap()
            .expect("test shared lock should be free")
    }

    fn write(path: &Path, bytes: &[u8]) {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        fs::write(path, bytes).unwrap();
    }

    const SCOPE: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

    fn transport(parent: &Path) -> PathBuf {
        let root = root(parent);
        fs::create_dir_all(root.join("blobs")).unwrap();
        fs::create_dir_all(root.join("repos")).unwrap();
        write(&root.join("version"), VERSION);
        root
    }

    fn scoped(root: &Path) -> PathBuf {
        root.join("blobs").join(SCOPE)
    }

    fn repository(root: &Path, folder: &str) -> PathBuf {
        root.join("repos").join(SCOPE).join(folder)
    }

    #[test]
    fn inspection_classifies_transport_files() {
        let temporary = tempfile::tempdir().unwrap();
        let parent = temporary.path();
        let root = transport(parent);
        let blobs_dir = scoped(&root);
        let repos = repository(&root, "models--o--n");
        write(&blobs_dir.join("sha256-aaa"), b"complete");
        write(&blobs_dir.join("sha256-bbb.part"), b"part");
        write(&blobs_dir.join("sha256-ccc.lock"), b"");
        write(&blobs_dir.join(".sha256-eee.part.corrupt-1-0"), b"bad");
        write(&blobs_dir.join(".sha256-fff.adopt-1-0"), b"adopt");
        write(&blobs_dir.join("notes.txt"), b"unknown");
        write(&blobs_dir.join("sha256-ddd"), b"live");
        let _active = hold(&blobs_dir.join("sha256-ddd.lock"));
        write(&repos.join("refs/main"), b"commit\n");
        write(
            &repos.join("snapshots/commit/model.safetensors"),
            b"snapshot",
        );

        let inspection =
            inspect(parent, &tempfile::tempdir().unwrap().path().to_path_buf()).unwrap();
        assert_eq!(inspection.transport.marker, "valid");
        assert!(!inspection.transport.acquisition_active);
        let blobs = &inspection.transport.blobs;
        assert_eq!(blobs.complete_files, 2);
        assert_eq!(
            blobs.complete_bytes,
            b"complete".len() as u64 + b"live".len() as u64
        );
        assert_eq!(blobs.partial_files, 1);
        assert_eq!(blobs.partial_bytes, b"part".len() as u64);
        assert_eq!(blobs.quarantined_files, 1);
        assert_eq!(blobs.quarantined_bytes, b"bad".len() as u64);
        assert_eq!(blobs.adopted_files, 1);
        assert_eq!(blobs.adopted_bytes, b"adopt".len() as u64);
        assert_eq!(blobs.lock_files, 2);
        assert_eq!(blobs.unknown_files, 1);
        assert_eq!(blobs.active_files, 1);
        assert_eq!(blobs.active_bytes, b"live".len() as u64);
        assert_eq!(inspection.transport.scopes.len(), 1);
        assert_eq!(inspection.transport.scopes[0].scope, SCOPE);
        let repository = &inspection.transport.repositories[0];
        assert_eq!(repository.scope, SCOPE);
        assert_eq!(repository.folder, "models--o--n");
        assert_eq!(repository.refs[0].revision, "main");
        assert_eq!(repository.refs[0].commit.as_deref(), Some("commit"));
        assert_eq!(repository.snapshots[0].files, 1);
        assert!(inspection.legacy.trees.is_empty());
        let document = serde_json::to_value(&inspection).unwrap();
        assert_eq!(document["transport"]["marker"], "valid");
        assert_eq!(document["transport"]["blobs"]["complete_files"], 2);
        assert_eq!(
            document["transport"]["repositories"][0]["folder"],
            "models--o--n"
        );
        assert!(document["legacy"]["trees"].is_array());
    }

    #[test]
    fn reclaim_removes_metadata_and_unlocked_files_only() {
        let temporary = tempfile::tempdir().unwrap();
        let parent = temporary.path();
        let root = transport(parent);
        let blobs_dir = scoped(&root);
        let repos = repository(&root, "models--o--n");
        write(&blobs_dir.join("sha256-aaa"), b"complete");
        write(&blobs_dir.join("sha256-bbb.part"), b"partial");
        write(&blobs_dir.join("sha256-ccc"), b"live");
        write(&blobs_dir.join("sha256-ccc.part"), b"live-part");
        write(&blobs_dir.join(".sha256-ddd.part.corrupt-1-0"), b"bad");
        write(&blobs_dir.join(".sha256-eee.adopt-1-0"), b"adopt");
        write(&blobs_dir.join(".sha256-ccc.adopt-1-0"), b"live-adopt");
        write(&blobs_dir.join("notes.txt"), b"unknown");
        let _active = hold(&blobs_dir.join("sha256-ccc.lock"));
        fs::create_dir_all(repos.join("snapshots/commit")).unwrap();
        fs::hard_link(
            blobs_dir.join("sha256-aaa"),
            repos.join("snapshots/commit/model.safetensors"),
        )
        .unwrap();
        write(&repos.join("refs/main"), b"commit\n");

        let reclaimed =
            reclaim(parent, &tempfile::tempdir().unwrap().path().to_path_buf()).unwrap();
        assert_eq!(reclaimed.complete_files, 1);
        assert_eq!(reclaimed.complete_bytes, b"complete".len() as u64);
        assert_eq!(reclaimed.partial_files, 1);
        assert_eq!(reclaimed.partial_bytes, b"partial".len() as u64);
        assert_eq!(reclaimed.quarantined_files, 1);
        assert_eq!(reclaimed.quarantined_bytes, b"bad".len() as u64);
        assert_eq!(reclaimed.adopted_files, 1);
        assert_eq!(reclaimed.adopted_bytes, b"adopt".len() as u64);
        assert_eq!(reclaimed.repository_refs, 1);
        assert_eq!(reclaimed.snapshot_files, 1);
        assert_eq!(reclaimed.active_files, 3);
        assert_eq!(
            reclaimed.active_bytes,
            (b"live".len() + b"live-part".len() + b"live-adopt".len()) as u64
        );
        assert_eq!(reclaimed.retained.len(), 1);
        assert_eq!(reclaimed.retained[0].scope, SCOPE);
        assert!(root.join("version").is_file());
        assert!(blobs_dir.join("sha256-ccc.lock").is_file());
        assert!(blobs_dir.join("sha256-ccc").is_file());
        assert!(blobs_dir.join("sha256-ccc.part").is_file());
        assert!(blobs_dir.join(".sha256-ccc.adopt-1-0").is_file());
        assert!(blobs_dir.join("notes.txt").is_file());
        assert!(!blobs_dir.join("sha256-aaa").exists());
        assert!(!blobs_dir.join("sha256-bbb.part").exists());
        assert!(!blobs_dir.join(".sha256-ddd.part.corrupt-1-0").exists());
        assert!(!blobs_dir.join(".sha256-eee.adopt-1-0").exists());
        assert!(root.join("repos").is_dir());
        assert!(root.join("repos").join(SCOPE).is_dir());
        assert!(repos.is_dir());
        assert!(!repos.join("refs").exists());
        assert!(!repos.join("snapshots").exists());
    }

    #[test]
    fn inspection_does_not_create_a_missing_cache() {
        let temporary = tempfile::tempdir().unwrap();
        let parent = temporary.path().join("downloads");
        let model_root = temporary.path().join("models");
        let inspection = inspect(&parent, &model_root).unwrap();
        assert!(!inspection.transport.present);
        assert!(inspection.legacy.trees.is_empty());
        assert!(!parent.exists());
        assert!(!model_root.exists());
    }

    #[test]
    fn reclaim_leaves_foreign_transport_roots_untouched() {
        let temporary = tempfile::tempdir().unwrap();
        let parent = temporary.path();
        let root = transport(parent);
        write(&root.join("version"), b"some-other-cache 1\n");
        write(&scoped(&root).join("sha256-aaa.part"), b"partial");

        let reclaimed =
            reclaim(parent, &tempfile::tempdir().unwrap().path().to_path_buf()).unwrap();
        assert_eq!(reclaimed.marker, "foreign");
        assert_eq!(reclaimed.complete_files, 0);
        assert_eq!(reclaimed.partial_files, 0);
        assert!(scoped(&root).join("sha256-aaa.part").is_file());
    }

    #[test]
    fn reclaim_of_absent_transport_preserves_unverified_legacy_staging() {
        let temporary = tempfile::tempdir().unwrap();
        let parent = temporary.path().join("downloads");
        let model_root = temporary.path().join("models");
        fs::create_dir_all(&parent).unwrap();
        let explicit = parent.join(".flare-hub-staging-abc");
        write(&explicit.join("models--o--n/blobs/sha256:a"), b"complete");
        write(
            &explicit.join("models--o--n/blobs/sha256:a.part"),
            b"partial",
        );

        let reclaimed = reclaim(&parent, &model_root).unwrap();
        assert_eq!(reclaimed.marker, "missing");
        assert!(!reclaimed.present);
        assert_eq!(reclaimed.legacy_trees, 0);
        assert_eq!(reclaimed.legacy_unverified, 1);
        assert_eq!(reclaimed.legacy_bytes, 0);
        assert!(explicit.is_dir());
    }

    #[test]
    fn legacy_cache_staging_is_reclaimed_only_when_its_locks_are_free() {
        let temporary = tempfile::tempdir().unwrap();
        let parent = temporary.path().join("downloads");
        let model_root = temporary.path().join("models");
        let active = model_root.join("staging/trees/transfer-live");
        write(&active.join("models--o--n/blobs/sha256:a"), b"live");
        let _lease = hold(&model_root.join("locks/staging/transfer-live.lock"));
        let transfer = model_root.join("staging/trees/transfer-busy");
        write(&transfer.join("models--o--n/blobs/sha256:b"), b"busy");
        let _blob = hold(&transfer.join("models--o--n/blobs/sha256:b.lock"));
        let abandoned = model_root.join("staging/trees/transfer-idle");
        write(&abandoned.join("models--o--n/blobs/sha256:c"), b"idle");
        write(&abandoned.join("models--o--n/blobs/sha256:c.lock"), b"");
        let export = model_root.join("staging/trees/export-writer");
        write(&export.join("model.safetensors"), b"export");
        let explicit_busy = parent.join(".flare-hub-staging-busy");
        write(&explicit_busy.join("models--o--n/blobs/sha256:d"), b"busy");
        let _explicit = hold(&explicit_busy.join("models--o--n/blobs/sha256:d.lock"));
        let unknown = parent.join(".flare-hub-staging-unknown");
        write(&unknown.join("models--o--n/blobs/sha256:e"), b"unknown");
        write(&unknown.join("unexpected.txt"), b"keep");
        let cache_unknown = model_root.join("staging/trees/transfer-unknown");
        write(
            &cache_unknown.join("models--o--n/blobs/sha256:f"),
            b"unknown",
        );
        write(&cache_unknown.join("stray.txt"), b"keep");
        write(&model_root.join("locks/staging/transfer-unknown.lock"), b"");

        let inspection = inspect(&parent, &model_root).unwrap();
        assert_eq!(inspection.legacy.trees.len(), 6);
        assert_eq!(inspection.legacy.active_trees, 3);
        let complete: usize = inspection
            .legacy
            .trees
            .iter()
            .map(|tree| tree.complete_files)
            .sum();
        assert_eq!(complete, 6);

        let reclaimed = reclaim(&parent, &model_root).unwrap();
        assert_eq!(reclaimed.legacy_active, 2);
        assert_eq!(reclaimed.legacy_unverified, 2);
        assert_eq!(reclaimed.legacy_unknown_trees, 1);
        assert_eq!(reclaimed.legacy_trees, 1);
        assert_eq!(reclaimed.legacy_bytes, b"idle".len() as u64);
        assert!(active.is_dir());
        assert!(transfer.is_dir());
        assert!(!abandoned.exists());
        assert!(explicit_busy.is_dir());
        assert!(unknown.is_dir());
        assert!(cache_unknown.is_dir());
        assert!(export.is_dir());
        assert!(
            model_root
                .join("locks/staging/transfer-live.lock")
                .is_file()
        );
    }

    #[test]
    fn installed_cleanup_reclaims_only_consumed_orphans() {
        let temporary = tempfile::tempdir().unwrap();
        let root = transport(temporary.path());
        let blobs = scoped(&root);
        let snapshots = repository(&root, "models--o--n").join("snapshots");
        write(&blobs.join("sha256-aaa"), b"shared");
        write(&blobs.join("sha256-bbb"), b"only");
        write(&blobs.join("sha256-ccc"), b"failed-complete");
        write(&blobs.join("sha256-ddd.part"), b"failed-part");
        write(&blobs.join(".sha256-eee.part.corrupt-1-0"), b"suspect");
        write(&blobs.join("sha256-fff.lock"), b"");
        fs::create_dir_all(snapshots.join("commit-1")).unwrap();
        fs::create_dir_all(snapshots.join("commit-2")).unwrap();
        fs::hard_link(
            blobs.join("sha256-aaa"),
            snapshots.join("commit-1/a.safetensors"),
        )
        .unwrap();
        fs::hard_link(
            blobs.join("sha256-bbb"),
            snapshots.join("commit-1/b.safetensors"),
        )
        .unwrap();
        fs::hard_link(
            blobs.join("sha256-aaa"),
            snapshots.join("commit-2/a.safetensors"),
        )
        .unwrap();

        let consumed = reclaim_installed(&root, SCOPE, "models--o--n", "commit-1").unwrap();
        assert!(!consumed.acquisition_active);
        assert_eq!(consumed.snapshot_files, 2);
        assert_eq!(consumed.complete_files, 1);
        assert_eq!(consumed.complete_bytes, b"only".len() as u64);
        assert!(!snapshots.join("commit-1").exists());
        assert!(snapshots.join("commit-2/a.safetensors").is_file());
        assert!(blobs.join("sha256-aaa").is_file());
        assert!(!blobs.join("sha256-bbb").exists());
        assert!(blobs.join("sha256-ccc").is_file());
        assert!(blobs.join("sha256-ddd.part").is_file());
        assert!(blobs.join(".sha256-eee.part.corrupt-1-0").is_file());
        assert!(blobs.join("sha256-fff.lock").is_file());
    }

    #[test]
    fn concurrent_cleanup_preserves_an_active_acquisition() {
        let temporary = tempfile::tempdir().unwrap();
        let root = transport(temporary.path());
        let blobs = scoped(&root);
        let snapshots = repository(&root, "models--o--n").join("snapshots");
        write(&blobs.join("sha256-aaa"), b"consumed");
        fs::create_dir_all(snapshots.join("commit")).unwrap();
        fs::hard_link(
            blobs.join("sha256-aaa"),
            snapshots.join("commit/model.safetensors"),
        )
        .unwrap();
        let lease = hold_shared(&acquisition_lease(&root));
        let consumed = std::thread::scope(|scope| {
            let root = root.clone();
            scope
                .spawn(move || reclaim_installed(&root, SCOPE, "models--o--n", "commit").unwrap())
                .join()
                .unwrap()
        });
        assert!(consumed.acquisition_active);
        assert!(consumed.deferred);
        assert_eq!(consumed.snapshot_files, 0);
        assert_eq!(consumed.complete_files, 0);
        assert!(
            root.join("repos")
                .join(SCOPE)
                .join("models--o--n/installed/commit")
                .is_file()
        );
        assert!(snapshots.join("commit/model.safetensors").is_file());
        assert!(blobs.join("sha256-aaa").is_file());

        drop(lease);
        let consumed = reclaim_installed(&root, SCOPE, "models--o--n", "commit").unwrap();
        assert!(!consumed.acquisition_active);
        assert!(!consumed.deferred);
        assert_eq!(consumed.snapshot_files, 1);
        assert_eq!(consumed.complete_files, 1);
        assert!(!snapshots.join("commit").exists());
        assert!(!blobs.join("sha256-aaa").exists());
        assert!(
            !root
                .join("repos")
                .join(SCOPE)
                .join("models--o--n/installed/commit")
                .exists()
        );
    }

    #[test]
    fn deferred_cleanup_runs_on_the_next_successful_install() {
        let temporary = tempfile::tempdir().unwrap();
        let root = transport(temporary.path());
        let blobs = scoped(&root);
        let snapshots = repository(&root, "models--o--n").join("snapshots");
        write(&blobs.join("sha256-aaa"), b"first");
        write(&blobs.join("sha256-bbb"), b"second");
        write(&blobs.join("sha256-ccc"), b"failed");
        for (commit, key) in [
            ("commit-1", "sha256-aaa"),
            ("commit-2", "sha256-bbb"),
            ("commit-failed", "sha256-ccc"),
        ] {
            fs::create_dir_all(snapshots.join(commit)).unwrap();
            fs::hard_link(
                blobs.join(key),
                snapshots.join(commit).join("model.safetensors"),
            )
            .unwrap();
        }
        let lease = hold_shared(&acquisition_lease(&root));
        let deferred = reclaim_installed(&root, SCOPE, "models--o--n", "commit-1").unwrap();
        assert!(deferred.acquisition_active);
        assert!(deferred.deferred);
        assert!(snapshots.join("commit-1/model.safetensors").is_file());
        drop(lease);

        let consumed = reclaim_installed(&root, SCOPE, "models--o--n", "commit-2").unwrap();
        assert!(!consumed.acquisition_active);
        assert_eq!(consumed.complete_files, 2);
        assert_eq!(
            consumed.complete_bytes,
            (b"first".len() + b"second".len()) as u64
        );
        assert!(!snapshots.join("commit-1").exists());
        assert!(!snapshots.join("commit-2").exists());
        assert!(!blobs.join("sha256-aaa").exists());
        assert!(!blobs.join("sha256-bbb").exists());
        assert!(snapshots.join("commit-failed/model.safetensors").is_file());
        assert!(blobs.join("sha256-ccc").is_file());
        assert!(
            !root
                .join("repos")
                .join(SCOPE)
                .join("models--o--n/installed/commit-1")
                .exists()
        );
    }

    #[test]
    fn concurrent_installed_cleanup_reclaims_once() {
        let temporary = tempfile::tempdir().unwrap();
        let root = transport(temporary.path());
        let blobs = scoped(&root);
        let snapshots = repository(&root, "models--o--n").join("snapshots");
        write(&blobs.join("sha256-aaa"), b"consumed");
        fs::create_dir_all(snapshots.join("commit")).unwrap();
        fs::hard_link(
            blobs.join("sha256-aaa"),
            snapshots.join("commit/model.safetensors"),
        )
        .unwrap();
        let (snapshot_files, complete_files): (usize, usize) = std::thread::scope(|scope| {
            let passes: Vec<_> = (0..4)
                .map(|_| {
                    let root = root.clone();
                    scope.spawn(move || {
                        let consumed =
                            reclaim_installed(&root, SCOPE, "models--o--n", "commit").unwrap();
                        (consumed.snapshot_files, consumed.complete_files)
                    })
                })
                .collect();
            passes
                .into_iter()
                .map(|pass| pass.join().unwrap())
                .fold((0, 0), |total, pass| (total.0 + pass.0, total.1 + pass.1))
        });
        assert_eq!(snapshot_files, 1);
        assert_eq!(complete_files, 1);
        assert!(!snapshots.join("commit").exists());
        assert!(!blobs.join("sha256-aaa").exists());
    }

    #[test]
    fn legacy_acquisition_holds_the_lease_until_the_tree_is_gone() {
        let temporary = tempfile::tempdir().unwrap();
        let parent = temporary.path().join("downloads");
        let model_root = temporary.path().join("models");
        let tree = model_root.join("staging/trees/transfer-idle");
        write(&tree.join("models--o--n/blobs/sha256:a"), b"idle");
        write(&model_root.join("locks/staging/transfer-idle.lock"), b"");
        let trees = legacy_trees(&parent, &model_root).unwrap();
        let guard = trees[0].acquire().unwrap();
        assert!(matches!(guard, LegacyAccess::Held { .. }));
        assert!(matches!(trees[0].acquire().unwrap(), LegacyAccess::Active));
        drop(guard);
        assert!(matches!(
            trees[0].acquire().unwrap(),
            LegacyAccess::Held { .. }
        ));

        let explicit = parent.join(".flare-hub-staging-leftover");
        write(&explicit.join("models--o--n/blobs/sha256:b"), b"leftover");
        let trees = legacy_trees(&parent, &model_root).unwrap();
        let leftover = trees
            .iter()
            .find(|tree| tree.path == explicit)
            .expect("explicit legacy tree");
        assert!(matches!(
            leftover.acquire().unwrap(),
            LegacyAccess::Unverified
        ));
    }

    #[test]
    fn concurrent_gc_preserves_an_active_acquisition() {
        let temporary = tempfile::tempdir().unwrap();
        let parent = temporary.path().join("downloads");
        let model_root = temporary.path().join("models");
        let root = transport(&parent);
        let blobs_dir = scoped(&root);
        let repos = repository(&root, "models--o--n");
        write(&blobs_dir.join("sha256-aaa"), b"complete");
        write(&blobs_dir.join("sha256-bbb.part"), b"partial");
        fs::create_dir_all(repos.join("snapshots/commit")).unwrap();
        fs::hard_link(
            blobs_dir.join("sha256-aaa"),
            repos.join("snapshots/commit/model.safetensors"),
        )
        .unwrap();
        write(&repos.join("refs/main"), b"commit\n");
        let lease = hold_shared(&acquisition_lease(&root));

        let inspection = inspect(&parent, &model_root).unwrap();
        assert!(inspection.transport.acquisition_active);
        let reclaimed = std::thread::scope(|scope| {
            let parent = parent.clone();
            let model_root = model_root.clone();
            scope
                .spawn(move || reclaim(&parent, &model_root).unwrap())
                .join()
                .unwrap()
        });
        assert!(reclaimed.acquisition_active);
        assert_eq!(reclaimed.complete_files, 0);
        assert_eq!(reclaimed.partial_files, 0);
        assert_eq!(reclaimed.repository_refs, 0);
        assert_eq!(reclaimed.snapshot_files, 0);
        assert!(blobs_dir.join("sha256-aaa").is_file());
        assert!(blobs_dir.join("sha256-bbb.part").is_file());
        assert!(repos.join("snapshots/commit/model.safetensors").is_file());
        assert!(repos.join("refs/main").is_file());

        drop(lease);
        let reclaimed = reclaim(&parent, &model_root).unwrap();
        assert!(!reclaimed.acquisition_active);
        assert_eq!(reclaimed.complete_files, 1);
        assert_eq!(reclaimed.partial_files, 1);
        assert_eq!(reclaimed.repository_refs, 1);
        assert_eq!(reclaimed.snapshot_files, 1);
        assert!(!blobs_dir.join("sha256-aaa").exists());
        assert!(!blobs_dir.join("sha256-bbb.part").exists());
        assert!(!repos.join("snapshots").exists());
        assert!(!repos.join("refs").exists());
    }

    #[test]
    fn concurrent_reclaim_preserves_an_active_blob() {
        let temporary = tempfile::tempdir().unwrap();
        let parent = temporary.path().join("downloads");
        let model_root = temporary.path().join("models");
        let root = transport(&parent);
        let blobs_dir = scoped(&root);
        write(&blobs_dir.join("sha256-aaa"), b"live");
        let lock = blobs_dir.join("sha256-aaa.lock");
        let active = hold(&lock);
        std::thread::scope(|scope| {
            let parent = parent.clone();
            let model_root = model_root.clone();
            let pass = scope.spawn(move || reclaim(&parent, &model_root).unwrap());
            let reclaimed = pass.join().unwrap();
            assert_eq!(reclaimed.active_files, 1);
            assert_eq!(reclaimed.complete_files, 0);
        });
        assert!(blobs_dir.join("sha256-aaa").is_file());
        drop(active);
        let reclaimed = reclaim(&parent, &model_root).unwrap();
        assert_eq!(reclaimed.complete_files, 1);
        assert!(!blobs_dir.join("sha256-aaa").exists());
        assert!(lock.is_file());
    }

    #[test]
    fn concurrent_reclaim_of_the_transport_root_is_idempotent() {
        let temporary = tempfile::tempdir().unwrap();
        let parent = temporary.path().join("downloads");
        let model_root = temporary.path().join("models");
        let root = transport(&parent);
        let blobs_dir = scoped(&root);
        let repos = repository(&root, "models--o--n");
        write(&blobs_dir.join("sha256-aaa"), b"complete");
        write(&blobs_dir.join("sha256-bbb.part"), b"partial");
        fs::create_dir_all(repos.join("snapshots/commit")).unwrap();
        fs::hard_link(
            blobs_dir.join("sha256-aaa"),
            repos.join("snapshots/commit/model.safetensors"),
        )
        .unwrap();
        write(&repos.join("refs/main"), b"commit\n");
        let (complete, partial): (usize, usize) = std::thread::scope(|scope| {
            let passes: Vec<_> = (0..4)
                .map(|_| {
                    let parent = parent.clone();
                    let model_root = model_root.clone();
                    scope.spawn(move || {
                        let reclaimed = reclaim(&parent, &model_root).unwrap();
                        (reclaimed.complete_files, reclaimed.partial_files)
                    })
                })
                .collect();
            passes
                .into_iter()
                .map(|pass| pass.join().unwrap())
                .fold((0, 0), |total, pass| (total.0 + pass.0, total.1 + pass.1))
        });
        assert_eq!((complete, partial), (1, 1));
        assert!(root.join("version").is_file());
        assert!(!blobs_dir.join("sha256-aaa").exists());
        assert!(!blobs_dir.join("sha256-bbb.part").exists());
    }

    #[test]
    fn concurrent_reclaim_deletes_a_cache_staging_tree_once() {
        let temporary = tempfile::tempdir().unwrap();
        let parent = temporary.path().join("downloads");
        let model_root = temporary.path().join("models");
        let tree = model_root.join("staging/trees/transfer-idle");
        write(&tree.join("models--o--n/blobs/sha256:a"), b"idle");
        write(&model_root.join("locks/staging/transfer-idle.lock"), b"");
        let removed: usize = std::thread::scope(|scope| {
            let passes: Vec<_> = (0..4)
                .map(|_| {
                    let parent = parent.clone();
                    let model_root = model_root.clone();
                    scope.spawn(move || reclaim(&parent, &model_root).unwrap().legacy_trees)
                })
                .collect();
            passes.into_iter().map(|pass| pass.join().unwrap()).sum()
        });
        assert_eq!(removed, 1);
        assert!(!tree.exists());
    }

    #[test]
    fn legacy_usage_classifies_repo_nested_metadata_and_hardlinked_blobs() {
        let temporary = tempfile::tempdir().unwrap();
        let parent = temporary.path().join("downloads");
        let model_root = temporary.path().join("models");
        let tree = model_root.join("staging/trees/transfer-nested");
        let blob = tree.join("models--o--n/blobs/sha256:a");
        let ref_file = tree.join("models--o--n/refs/main");
        let snap_dir = tree.join("models--o--n/snapshots/commit-1");
        let nested_in_snap = snap_dir.join("blobs/nested.bin");
        let snap_lock = snap_dir.join("Cargo.lock");
        let long_repo_dir = format!("models--org--{}", "a".repeat(120));
        write(&blob, b"blob-payload");
        write(&ref_file, b"commit-1\n");
        write(&nested_in_snap, b"meta");
        write(&snap_lock, b"snap-lock");
        write(&tree.join("models--o--n/blobs/sha256:a.lock"), b"lock");
        write(
            &tree.join("models--org--model--v2/blobs/sha256:b"),
            b"double-dash",
        );
        write(
            &tree.join("models--my--org--model--v2/refs/main"),
            b"commit-2\n",
        );
        write(
            &tree.join("models--owner--core--main/blobs/sha256:c"),
            b"core-main",
        );
        write(
            &tree.join(&long_repo_dir).join("refs/main"),
            b"commit-long\n",
        );
        fs::create_dir_all(&snap_dir).unwrap();
        fs::hard_link(&blob, tree.join("models--o--n/blobs/sha256:a.part")).unwrap();
        fs::hard_link(&blob, snap_dir.join("000-model.safetensors")).unwrap();
        std::os::unix::fs::symlink("../../blobs/sha256:a", snap_dir.join("link.safetensors"))
            .unwrap();
        write(&model_root.join("locks/staging/transfer-nested.lock"), b"");

        let usage = legacy_usage(&tree).unwrap();
        assert_eq!(usage.unknown_files, 0);
        assert_eq!(usage.complete_files, 3);
        assert_eq!(
            usage.complete_bytes,
            (b"blob-payload".len() + b"double-dash".len() + b"core-main".len()) as u64
        );
        assert_eq!(usage.partial_files, 0);
        assert_eq!(usage.partial_bytes, 0);
        assert_eq!(
            usage.bytes,
            (b"blob-payload".len()
                + b"commit-1\n".len()
                + b"meta".len()
                + b"snap-lock".len()
                + b"double-dash".len()
                + b"commit-2\n".len()
                + b"core-main".len()
                + b"commit-long\n".len()) as u64
        );

        // Valid Hugging Face repo identifiers with `--`, single-segment `--`, and >96-byte (<=128-byte) segments match.
        for valid in [
            "models--org--model--v2/blobs/sha256:a",
            "models--my--org--model--v2/blobs/sha256:a",
            "models--owner--core--main/blobs/sha256:a",
            "models--alpha.--beta/blobs/sha256:a",
        ] {
            assert!(
                matches!(
                    classify_legacy_relative(Path::new(valid)),
                    LegacyEntryKind::Blob
                ),
                "expected legacy blob classification for {valid}"
            );
        }
        assert!(matches!(
            classify_legacy_relative(Path::new(&format!("{long_repo_dir}/blobs/sha256:a"))),
            LegacyEntryKind::Blob
        ));
        let split_fallback_repo_dir = format!("models--o--{}", "a".repeat(126));
        assert!(matches!(
            classify_legacy_relative(Path::new(&format!(
                "{split_fallback_repo_dir}/blobs/sha256:a"
            ))),
            LegacyEntryKind::Blob
        ));
        let split_fallback_git_dir = format!("models--o--{}.git", "a".repeat(122));
        assert!(matches!(
            classify_legacy_relative(Path::new(&format!(
                "{split_fallback_git_dir}/refs/personal-notes.txt"
            ))),
            LegacyEntryKind::Unknown
        ));
        let overlong_repo_dir = format!("models--org--{}", "a".repeat(129));
        assert!(matches!(
            classify_legacy_relative(Path::new(&format!("{overlong_repo_dir}/blobs/sha256:a"))),
            LegacyEntryKind::Unknown
        ));

        // Unrecognized or malformed repo directories containing blobs/, refs/, or .lock files stay unknown.
        assert!(matches!(
            classify_legacy_relative(Path::new("unrelated/blobs/data")),
            LegacyEntryKind::Unknown
        ));
        assert!(matches!(
            classify_legacy_relative(Path::new("unrelated/refs/document")),
            LegacyEntryKind::Unknown
        ));
        assert!(matches!(
            classify_legacy_relative(Path::new("models--/refs/personal-notes.txt")),
            LegacyEntryKind::Unknown
        ));
        assert!(matches!(
            classify_legacy_relative(Path::new("models--o--/blobs/sha256:a")),
            LegacyEntryKind::Unknown
        ));
        assert!(matches!(
            classify_legacy_relative(Path::new(
                "models--owner--repo..extra/refs/personal-notes.txt"
            )),
            LegacyEntryKind::Unknown
        ));
        assert!(matches!(
            classify_legacy_relative(Path::new("models--owner--repo-/refs/personal-notes.txt")),
            LegacyEntryKind::Unknown
        ));
        assert!(matches!(
            classify_legacy_relative(Path::new("models--owner--personal notes/refs/document.txt")),
            LegacyEntryKind::Unknown
        ));
        assert!(matches!(
            classify_legacy_relative(Path::new("models--owner---repo/refs/document.txt")),
            LegacyEntryKind::Unknown
        ));
        assert!(matches!(
            classify_legacy_relative(Path::new("snapshots/personal-notes.txt")),
            LegacyEntryKind::Unknown
        ));
        assert!(matches!(
            classify_legacy_relative(Path::new("models--o--n/snapshots/personal-notes.txt")),
            LegacyEntryKind::Unknown
        ));
        assert!(matches!(
            classify_legacy_relative(Path::new(
                "models--owner--notes.git/refs/personal-notes.txt"
            )),
            LegacyEntryKind::Unknown
        ));
        let malformed_tree = model_root.join("staging/trees/transfer-malformed-repo");
        write(&malformed_tree.join("models--o--n/blobs/sha256:a"), b"ok");
        write(
            &malformed_tree.join("models--/refs/personal-notes.txt"),
            b"keep-notes",
        );
        write(
            &malformed_tree.join("models--owner--personal notes/refs/document.txt"),
            b"keep-spaced",
        );
        write(
            &malformed_tree.join("models--owner---repo/refs/document.txt"),
            b"keep-triple-dash",
        );
        write(
            &malformed_tree.join("models--o--n/snapshots/personal-notes.txt"),
            b"keep-snapshot-root-file",
        );
        write(
            &malformed_tree.join("models--owner--notes.git/refs/personal-notes.txt"),
            b"keep-git-suffix",
        );
        write(
            &malformed_tree.join("models--owner--notes.git/snapshots/commit1/personal-notes.txt"),
            b"keep-git-snapshot",
        );
        write(
            &model_root.join("locks/staging/transfer-malformed-repo.lock"),
            b"",
        );
        let malformed_usage = legacy_usage(&malformed_tree).unwrap();
        assert_eq!(malformed_usage.unknown_files, 6);

        let invalid_repo_tree = model_root.join("staging/trees/transfer-invalid-repo");
        write(
            &invalid_repo_tree.join("models--o--n/blobs/sha256:a"),
            b"ok",
        );
        write(
            &invalid_repo_tree.join("models--owner--repo..extra/refs/personal-notes.txt"),
            b"keep-dotdot",
        );
        write(
            &model_root.join("locks/staging/transfer-invalid-repo.lock"),
            b"",
        );
        let invalid_repo_usage = legacy_usage(&invalid_repo_tree).unwrap();
        assert_eq!(invalid_repo_usage.unknown_files, 1);

        let stray_lock_tree = model_root.join("staging/trees/transfer-stray-lock");
        write(&stray_lock_tree.join("models--o--n/blobs/sha256:a"), b"ok");
        write(&stray_lock_tree.join("unrelated/Cargo.lock"), b"lock");
        let stray_usage = legacy_usage(&stray_lock_tree).unwrap();
        assert_eq!(stray_usage.unknown_files, 1);
        assert_eq!(stray_usage.bytes, (b"ok".len() + b"lock".len()) as u64);
        fs::remove_dir_all(&stray_lock_tree).unwrap();

        let reclaimed = reclaim(&parent, &model_root).unwrap();
        assert_eq!(reclaimed.legacy_trees, 1);
        assert_eq!(reclaimed.legacy_unknown_trees, 2);
        assert_eq!(reclaimed.legacy_bytes, usage.bytes);
        assert!(!tree.exists());
        assert!(
            malformed_tree
                .join("models--/refs/personal-notes.txt")
                .is_file()
        );
        assert!(
            malformed_tree
                .join("models--owner--personal notes/refs/document.txt")
                .is_file()
        );
        assert!(
            malformed_tree
                .join("models--owner---repo/refs/document.txt")
                .is_file()
        );
        assert!(
            malformed_tree
                .join("models--o--n/snapshots/personal-notes.txt")
                .is_file()
        );
        assert!(
            malformed_tree
                .join("models--owner--notes.git/refs/personal-notes.txt")
                .is_file()
        );
        assert!(
            malformed_tree
                .join("models--owner--notes.git/snapshots/commit1/personal-notes.txt")
                .is_file()
        );
        assert!(
            invalid_repo_tree
                .join("models--owner--repo..extra/refs/personal-notes.txt")
                .is_file()
        );
    }

    #[test]
    fn marker_and_ref_inspection_reject_symlinks_and_oversized_files() {
        let temporary = tempfile::tempdir().unwrap();
        let parent = temporary.path().join("downloads");
        let model_root = temporary.path().join("models");
        let root = transport(&parent);
        let external_version = temporary.path().join("external-version");
        write(&external_version, VERSION);
        let external_secret = temporary.path().join("secret.txt");
        write(&external_secret, b"secret-token-value\n");

        // Regular, oversized whitespace-padded, and symlinked refs in a valid transport root.
        let repos = repository(&root, "models--o--n");
        write(&repos.join("refs/main"), b"  abc123\n");
        let padded_oversized = format!("{}abc123\n", " ".repeat(260));
        write(&repos.join("refs/oversized"), padded_oversized.as_bytes());
        std::os::unix::fs::symlink(&external_secret, repos.join("refs/symlinked")).unwrap();

        let inspection = inspect(&parent, &model_root).unwrap();
        let refs = &inspection.transport.repositories[0].refs;
        let by_rev: HashMap<&str, Option<&str>> = refs
            .iter()
            .map(|r| (r.revision.as_str(), r.commit.as_deref()))
            .collect();
        assert_eq!(by_rev.get("main"), Some(&Some("abc123")));
        assert_eq!(by_rev.get("oversized"), Some(&None));
        assert_eq!(by_rev.get("symlinked"), Some(&None));

        // Symlinked version marker must be treated as foreign and block reclamation.
        fs::remove_file(root.join("version")).unwrap();
        std::os::unix::fs::symlink(&external_version, root.join("version")).unwrap();
        write(&scoped(&root).join("sha256-aaa"), b"keep");
        let reclaimed = reclaim(&parent, &model_root).unwrap();
        assert_eq!(reclaimed.marker, "foreign");
        assert_eq!(reclaimed.complete_files, 0);
        assert!(scoped(&root).join("sha256-aaa").is_file());

        // Oversized version marker must also be treated as foreign.
        fs::remove_file(root.join("version")).unwrap();
        write(&root.join("version"), &vec![b'x'; 1024]);
        assert!(matches!(Marker::read(&root).unwrap(), Marker::Foreign));

        // Stray Unix domain socket at version must be treated as foreign (ENXIO -> Ok(None)).
        let socket_root = temporary.path().join("v");
        fs::create_dir_all(&socket_root).unwrap();
        match std::os::unix::net::UnixListener::bind(socket_root.join("version")) {
            Ok(_socket) => {
                assert!(matches!(
                    Marker::read(&socket_root).unwrap(),
                    Marker::Foreign
                ));
            }
            Err(error) if error.kind() == io::ErrorKind::InvalidInput => {}
            Err(error) => panic!("failed to bind test Unix socket: {error}"),
        }
    }

    #[test]
    fn symlinked_transport_containers_are_not_traversed_or_deleted() {
        let temporary = tempfile::tempdir().unwrap();
        let external = temporary.path().join("external");
        let external_root = transport(&external);
        write(&scoped(&external_root).join("sha256-aaa"), b"keep-root");

        // 1. Symlinked transport root (with and without trailing separator) must not
        // be inspected as present or reclaimed, and must not receive install records.
        let external_snap = external_root
            .join("repos")
            .join(SCOPE)
            .join("models--o--n/snapshots/commit-ext/payload");
        fs::create_dir_all(external_snap.parent().unwrap()).unwrap();
        fs::hard_link(scoped(&external_root).join("sha256-aaa"), &external_snap).unwrap();

        let parent_a = temporary.path().join("parent-a");
        fs::create_dir_all(parent_a.join("transport/hub")).unwrap();
        std::os::unix::fs::symlink(&external_root, root(&parent_a)).unwrap();
        let inspection_a = inspect(&parent_a, &temporary.path().join("models-a")).unwrap();
        assert!(!inspection_a.transport.present);
        let reclaimed_a = reclaim(&parent_a, &temporary.path().join("models-a")).unwrap();
        assert!(!reclaimed_a.present);
        assert_eq!(reclaimed_a.complete_files, 0);
        let trailing_root_a = PathBuf::from(format!("{}/", root(&parent_a).display()));
        let consumed_a =
            reclaim_installed(&trailing_root_a, SCOPE, "models--o--n", "commit-ext").unwrap();
        assert_eq!(consumed_a.complete_files, 0);
        assert!(scoped(&external_root).join("sha256-aaa").is_file());
        assert!(external_snap.is_file());
        assert!(
            !external_root
                .join("repos")
                .join(SCOPE)
                .join("models--o--n/installed")
                .exists()
        );

        // 2. Symlinked blobs/ and repos/ containers inside a real transport root must be skipped.
        let parent_b = temporary.path().join("parent-b");
        let root_b = root(&parent_b);
        fs::create_dir_all(&root_b).unwrap();
        write(&root_b.join("version"), VERSION);
        let external_blobs = temporary.path().join("ext-blobs");
        let external_repos = temporary.path().join("ext-repos");
        write(&external_blobs.join(SCOPE).join("sha256-bbb"), b"keep-blob");
        write(
            &external_repos
                .join(SCOPE)
                .join("models--o--n/snapshots/commit/model.safetensors"),
            b"keep-snap",
        );
        std::os::unix::fs::symlink(&external_blobs, root_b.join("blobs")).unwrap();
        std::os::unix::fs::symlink(&external_repos, root_b.join("repos")).unwrap();

        let reclaimed_b = reclaim(&parent_b, &temporary.path().join("models-b")).unwrap();
        assert_eq!(reclaimed_b.complete_files, 0);
        assert_eq!(reclaimed_b.snapshot_files, 0);
        assert!(external_blobs.join(SCOPE).join("sha256-bbb").is_file());
        assert!(
            external_repos
                .join(SCOPE)
                .join("models--o--n/snapshots/commit/model.safetensors")
                .is_file()
        );

        // 3. Symlinked installed/ directory must cause reclaim_installed to fail closed
        // without creating records outside the transport root.
        let parent_c = temporary.path().join("parent-c");
        let root_c = transport(&parent_c);
        let repo_c = repository(&root_c, "models--o--n");
        let external_installed = temporary.path().join("ext-installed");
        fs::create_dir_all(&repo_c).unwrap();
        fs::create_dir_all(&external_installed).unwrap();
        std::os::unix::fs::symlink(&external_installed, repo_c.join("installed")).unwrap();
        assert!(reclaim_installed(&root_c, SCOPE, "models--o--n", "commit-c").is_err());
        assert!(!external_installed.join("commit-c").exists());

        // 4. Symlinked intermediate transport/hub/ and transport/ directories must not be traversed or reclaimed.
        let parent_d = temporary.path().join("parent-d");
        fs::create_dir_all(parent_d.join("transport")).unwrap();
        std::os::unix::fs::symlink(
            external.join("transport/hub"),
            parent_d.join("transport/hub"),
        )
        .unwrap();
        let inspection_d = inspect(&parent_d, &temporary.path().join("models-d")).unwrap();
        assert!(!inspection_d.transport.present);
        let reclaimed_d = reclaim(&parent_d, &temporary.path().join("models-d")).unwrap();
        assert!(!reclaimed_d.present);
        assert_eq!(reclaimed_d.complete_files, 0);
        let consumed_d =
            reclaim_installed(&root(&parent_d), SCOPE, "models--o--n", "commit-ext").unwrap();
        assert_eq!(consumed_d.complete_files, 0);
        assert!(scoped(&external_root).join("sha256-aaa").is_file());
        assert!(external_snap.is_file());
        assert!(
            !external_root
                .join("repos")
                .join(SCOPE)
                .join("models--o--n/installed")
                .exists()
        );

        let parent_e = temporary.path().join("parent-e");
        fs::create_dir_all(&parent_e).unwrap();
        std::os::unix::fs::symlink(external.join("transport"), parent_e.join("transport")).unwrap();
        let inspection_e = inspect(&parent_e, &temporary.path().join("models-e")).unwrap();
        assert!(!inspection_e.transport.present);
        let reclaimed_e = reclaim(&parent_e, &temporary.path().join("models-e")).unwrap();
        assert!(!reclaimed_e.present);
        assert_eq!(reclaimed_e.complete_files, 0);
        let consumed_e =
            reclaim_installed(&root(&parent_e), SCOPE, "models--o--n", "commit-ext").unwrap();
        assert_eq!(consumed_e.complete_files, 0);
        assert!(scoped(&external_root).join("sha256-aaa").is_file());
        assert!(external_snap.is_file());
        assert!(
            !external_root
                .join("repos")
                .join(SCOPE)
                .join("models--o--n/installed")
                .exists()
        );

        // 5. Symlinked refs/, snapshots/, and installed/ containers under a real repository
        // directory must not be traversed, counted, or deleted during reclaim.
        let parent_f = temporary.path().join("parent-f");
        let root_f = transport(&parent_f);
        let repo_f = repository(&root_f, "models--o--n");
        fs::create_dir_all(&repo_f).unwrap();
        let ext_refs = temporary.path().join("ext-refs-f");
        let ext_snaps = temporary.path().join("ext-snaps-f");
        let ext_inst = temporary.path().join("ext-inst-f");
        write(&ext_refs.join("main"), b"keep-ref");
        write(&ext_snaps.join("commit/model.safetensors"), b"keep-snap");
        write(&ext_inst.join("commit"), b"commit");
        std::os::unix::fs::symlink(&ext_refs, repo_f.join("refs")).unwrap();
        std::os::unix::fs::symlink(&ext_snaps, repo_f.join("snapshots")).unwrap();
        std::os::unix::fs::symlink(&ext_inst, repo_f.join("installed")).unwrap();
        assert_eq!(count_files(&repo_f.join("refs")).unwrap(), 0);
        assert_eq!(count_files(&repo_f.join("snapshots")).unwrap(), 0);

        let reclaimed_f = reclaim(&parent_f, &temporary.path().join("models-f")).unwrap();
        assert_eq!(reclaimed_f.repository_refs, 0);
        assert_eq!(reclaimed_f.snapshot_files, 0);
        assert!(ext_refs.join("main").is_file());
        assert!(ext_snaps.join("commit/model.safetensors").is_file());
        assert!(ext_inst.join("commit").is_file());
        assert!(
            fs::symlink_metadata(repo_f.join("refs"))
                .unwrap()
                .file_type()
                .is_symlink()
        );
        assert!(
            fs::symlink_metadata(repo_f.join("snapshots"))
                .unwrap()
                .file_type()
                .is_symlink()
        );
        assert!(
            fs::symlink_metadata(repo_f.join("installed"))
                .unwrap()
                .file_type()
                .is_symlink()
        );
    }
}

#[cfg(test)]
mod adoption_tests {
    use super::*;

    #[test]
    fn installed_cleanup_preserves_other_snapshots_and_unlinks_sealed_blobs() {
        let temp = tempfile::tempdir().unwrap();
        let root = root(temp.path());
        let scope = "a".repeat(64);
        let other_scope = "b".repeat(64);
        let folder = "models--owner--model";
        let blobs = root.join("blobs").join(&scope);
        let blob = blobs.join("etag");
        let snapshot = |scope: &str| {
            root.join("repos")
                .join(scope)
                .join(folder)
                .join("snapshots/commit/payload")
        };
        let initial = snapshot(&scope);
        let other = snapshot(&other_scope);
        let installed = temp.path().join("installed");
        fs::create_dir_all(&blobs).unwrap();
        fs::write(root.join("version"), VERSION).unwrap();
        fs::write(&blob, b"payload").unwrap();
        for alias in [&initial, &other, &installed] {
            fs::create_dir_all(alias.parent().unwrap()).unwrap();
            fs::hard_link(&blob, alias).unwrap();
        }
        let mut permissions = installed.metadata().unwrap().permissions();
        permissions.set_readonly(true);
        fs::set_permissions(&installed, permissions).unwrap();

        let consumed = reclaim_installed(&root, &scope, folder, "commit").unwrap();
        assert_eq!(consumed.complete_files, 0);
        assert!(!initial.exists());
        assert!(other.is_file());
        assert!(blob.is_file());

        let consumed = reclaim_installed(&root, &other_scope, folder, "commit").unwrap();
        assert_eq!(consumed.complete_files, 1);
        assert_eq!(consumed.complete_bytes, 0);
        assert!(!blob.exists());
        assert_eq!(fs::read(&installed).unwrap(), b"payload");
        assert!(installed.metadata().unwrap().permissions().readonly());
        remove_file(&installed).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn installed_cleanup_retries_after_snapshot_scan_error() {
        use std::os::unix::fs::PermissionsExt;
        let temp = tempfile::tempdir().unwrap();
        let root = root(temp.path());
        let scope = "a".repeat(64);
        let folder = "models--owner--model";
        let blob = root.join("blobs").join(&scope).join("etag");
        let snapshot = root
            .join("repos")
            .join(&scope)
            .join(folder)
            .join("snapshots/commit/payload");
        let blocked = root.join("repos").join("b".repeat(64));
        for directory in [blob.parent().unwrap(), snapshot.parent().unwrap(), &blocked] {
            fs::create_dir_all(directory).unwrap();
        }
        fs::write(root.join("version"), VERSION).unwrap();
        fs::write(&blob, b"payload").unwrap();
        fs::hard_link(&blob, &snapshot).unwrap();
        let installed = temp.path().join("installed");
        fs::hard_link(&blob, &installed).unwrap();

        let permissions = blocked.metadata().unwrap().permissions();
        fs::set_permissions(&blocked, fs::Permissions::from_mode(0)).unwrap();
        let readable = fs::read_dir(&blocked).is_ok();
        let cleanup = reclaim_installed(&root, &scope, folder, "commit");
        fs::set_permissions(&blocked, permissions).unwrap();
        if readable {
            // A privileged test process can still read a mode-000 directory.
            return;
        }
        assert!(cleanup.is_err());
        assert!(snapshot.is_file());
        assert!(blob.is_file());
        let mut deferred_flag = false;
        assert_eq!(
            all_recorded_installs(&root, &mut deferred_flag).unwrap(),
            vec![(scope.clone(), folder.to_owned(), "commit".to_owned())]
        );
        assert!(!deferred_flag);

        reclaim_installed(&root, &scope, folder, "later-commit").unwrap();
        assert!(!snapshot.exists());
        assert!(!blob.exists());
        assert!(installed.is_file());
    }

    #[test]
    fn deferred_cleanup_reclaims_commits_across_repositories() {
        let temporary = tempfile::tempdir().unwrap();
        let root = root(temporary.path());
        fs::create_dir_all(root.join("blobs")).unwrap();
        fs::create_dir_all(root.join("repos")).unwrap();
        fs::write(root.join("version"), VERSION).unwrap();
        let scope_a = "1".repeat(64);
        let scope_b = "2".repeat(64);
        let blobs_a = root.join("blobs").join(&scope_a);
        let blobs_b = root.join("blobs").join(&scope_b);
        let snap_a = root
            .join("repos")
            .join(&scope_a)
            .join("models--o--alpha/snapshots/commit-a");
        let snap_b = root
            .join("repos")
            .join(&scope_b)
            .join("models--o--beta/snapshots/commit-b");
        fs::create_dir_all(&blobs_a).unwrap();
        fs::create_dir_all(&blobs_b).unwrap();
        fs::write(blobs_a.join("sha256-aaa"), b"alpha-bytes").unwrap();
        fs::write(blobs_b.join("sha256-bbb"), b"beta-payload").unwrap();
        fs::create_dir_all(&snap_a).unwrap();
        fs::create_dir_all(&snap_b).unwrap();
        fs::hard_link(blobs_a.join("sha256-aaa"), snap_a.join("model.safetensors")).unwrap();
        fs::hard_link(blobs_b.join("sha256-bbb"), snap_b.join("model.safetensors")).unwrap();

        let lease = crate::file_lock::FileLock::try_shared(&acquisition_lease(&root))
            .unwrap()
            .expect("test shared lock should be free");
        let deferred = reclaim_installed(&root, &scope_a, "models--o--alpha", "commit-a").unwrap();
        assert!(deferred.acquisition_active);
        assert!(deferred.deferred);
        assert!(snap_a.join("model.safetensors").is_file());
        drop(lease);

        // Unrelated files under another folder's installed/ directory whose content
        // does not match a Flare install record must be preserved across global sweeps.
        let unrelated_note = root
            .join("repos")
            .join(&scope_a)
            .join("personal/installed/notes.txt");
        fs::create_dir_all(unrelated_note.parent().unwrap()).unwrap();
        fs::write(&unrelated_note, b"personal notes").unwrap();

        let consumed = reclaim_installed(&root, &scope_b, "models--o--beta", "commit-b").unwrap();
        assert!(!consumed.acquisition_active);
        assert!(!consumed.deferred);
        assert_eq!(consumed.complete_files, 2);
        assert_eq!(consumed.snapshot_files, 2);
        assert_eq!(
            consumed.complete_bytes,
            (b"alpha-bytes".len() + b"beta-payload".len()) as u64
        );
        assert!(!snap_a.exists());
        assert!(!snap_b.exists());
        assert!(!blobs_a.join("sha256-aaa").exists());
        assert!(!blobs_b.join("sha256-bbb").exists());
        assert_eq!(fs::read(&unrelated_note).unwrap(), b"personal notes");
        let mut deferred_flag = false;
        assert!(
            all_recorded_installs(&root, &mut deferred_flag)
                .unwrap()
                .is_empty()
        );
        assert!(!deferred_flag);
    }

    #[test]
    fn reclaim_installed_preserves_released_bytes_across_blob_lock_retry() {
        let temporary = tempfile::tempdir().unwrap();
        let root = root(temporary.path());
        let scope = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
        let blobs = root.join("blobs").join(scope);
        let snapshot = root
            .join("repos")
            .join(scope)
            .join("models--o--n/snapshots/commit-1");
        fs::create_dir_all(&blobs).unwrap();
        fs::create_dir_all(&snapshot).unwrap();
        fs::write(root.join("version"), VERSION).unwrap();
        fs::write(blobs.join("sha256-aaa"), b"first-blob").unwrap();
        fs::write(blobs.join("sha256-bbb"), b"second-blob-bytes").unwrap();
        fs::hard_link(blobs.join("sha256-aaa"), snapshot.join("a.safetensors")).unwrap();
        fs::hard_link(blobs.join("sha256-bbb"), snapshot.join("b.safetensors")).unwrap();

        let locked = crate::file_lock::FileLock::try_exclusive(&blobs.join("sha256-bbb.lock"))
            .unwrap()
            .expect("test lock should be free");
        let first = reclaim_installed(&root, scope, "models--o--n", "commit-1").unwrap();
        assert!(!first.acquisition_active);
        assert!(first.deferred);
        assert_eq!(first.complete_files, 1);
        assert_eq!(first.complete_bytes, 0);
        assert_eq!(first.snapshot_files, 0);
        assert!(!blobs.join("sha256-aaa").exists());
        assert!(blobs.join("sha256-bbb").is_file());
        assert!(snapshot.is_dir());
        drop(locked);

        let second = reclaim_installed(&root, scope, "models--o--n", "commit-1").unwrap();
        assert!(!second.acquisition_active);
        assert!(!second.deferred);
        assert_eq!(second.complete_files, 1);
        assert_eq!(second.snapshot_files, 2);
        assert_eq!(
            second.complete_bytes,
            (b"first-blob".len() + b"second-blob-bytes".len()) as u64
        );
        assert!(!blobs.join("sha256-bbb").exists());
        assert!(!snapshot.exists());
        let mut deferred_flag = false;
        assert!(
            all_recorded_installs(&root, &mut deferred_flag)
                .unwrap()
                .is_empty()
        );
        assert!(!deferred_flag);
    }

    #[test]
    fn marker_and_ref_inspection_reject_oversized_and_directory_entries() {
        let temporary = tempfile::tempdir().unwrap();
        let parent = temporary.path().join("downloads");
        let model_root = temporary.path().join("models");
        let root = root(&parent);
        let scope = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
        let refs_dir = root.join("repos").join(scope).join("models--o--n/refs");
        fs::create_dir_all(refs_dir.join("dir-ref")).unwrap();
        fs::write(root.join("version"), VERSION).unwrap();
        fs::write(refs_dir.join("main"), b"  abc123\n").unwrap();
        let padded_oversized = format!("{}abc123\n", " ".repeat(260));
        fs::write(refs_dir.join("oversized"), padded_oversized.as_bytes()).unwrap();

        let inspection = inspect(&parent, &model_root).unwrap();
        let refs = &inspection.transport.repositories[0].refs;
        let by_rev: HashMap<&str, Option<&str>> = refs
            .iter()
            .map(|r| (r.revision.as_str(), r.commit.as_deref()))
            .collect();
        assert_eq!(by_rev.get("main"), Some(&Some("abc123")));
        assert_eq!(by_rev.get("oversized"), Some(&None));
        assert!(
            open_regular_nofollow(&refs_dir.join("dir-ref"))
                .unwrap()
                .is_none()
        );
        assert_eq!(
            open_regular_nofollow(&refs_dir.join("missing-ref"))
                .unwrap_err()
                .kind(),
            io::ErrorKind::NotFound
        );

        fs::remove_file(root.join("version")).unwrap();
        fs::create_dir(root.join("version")).unwrap();
        assert!(matches!(Marker::read(&root).unwrap(), Marker::Foreign));
        fs::remove_dir(root.join("version")).unwrap();
        fs::write(root.join("version"), vec![b'x'; 1024]).unwrap();
        assert!(matches!(Marker::read(&root).unwrap(), Marker::Foreign));
    }

    #[test]
    fn valid_component_rejects_windows_reserved_and_path_escaping_names() {
        for valid in ["commit-1", "models--o--n", "a1b2c3d4", "v1.0", "console"] {
            assert!(valid_component(valid), "expected valid component: {valid}");
        }
        for invalid in [
            "",
            ".",
            "..",
            "a/b",
            "a\\b",
            "C:",
            "commit:stream",
            "release.",
            "release ",
            "bad\0name",
            "bad\nname",
            "bad\u{007f}name",
            "bad<name>",
            "bad*name",
            "CON",
            "nul.txt",
            "com1",
            "LPT9.bin",
            "COM\u{00b9}",
            "COM\u{00b2}.txt",
            "lpt\u{00b3}.bin",
            "NUL .txt",
            "CONIN$",
            "conout$.log",
        ] {
            assert!(
                !valid_component(invalid),
                "expected invalid component: {invalid:?}"
            );
        }

        let temp = tempfile::tempdir().unwrap();
        let root = root(temp.path());
        let scope = "a".repeat(64);
        fs::create_dir_all(
            root.join("repos")
                .join(&scope)
                .join("models--o--n/snapshots/release"),
        )
        .unwrap();
        fs::write(root.join("version"), VERSION).unwrap();
        let kept = root
            .join("repos")
            .join(&scope)
            .join("models--o--n/snapshots/release/model.safetensors");
        fs::write(&kept, b"keep").unwrap();
        assert!(reclaim_installed(&root, &scope, "models--o--n", "release.").is_err());
        assert!(reclaim_installed(&root, &scope, "models--o--n", "C:").is_err());
        assert!(reclaim_installed(&root, &scope, "models--o--n", "CON").is_err());
        assert!(kept.is_file());
    }

    #[cfg(unix)]
    #[test]
    fn deferred_cleanup_skips_inaccessible_repo_and_reclaims_healthy_repo() {
        use std::os::unix::fs::PermissionsExt;
        let temp = tempfile::tempdir().unwrap();
        let root = root(temp.path());
        let scope_a = "1".repeat(64);
        let scope_b = "2".repeat(64);
        let blob_a = root.join("blobs").join(&scope_a).join("sha256-aaa");
        let snap_a = root
            .join("repos")
            .join(&scope_a)
            .join("models--o--alpha/snapshots/commit-a/payload");
        let blocked_scope = root.join("repos").join(&scope_b);
        for dir in [
            blob_a.parent().unwrap(),
            snap_a.parent().unwrap(),
            &blocked_scope,
        ] {
            fs::create_dir_all(dir).unwrap();
        }
        fs::write(root.join("version"), VERSION).unwrap();
        fs::write(&blob_a, b"unshared-alpha").unwrap();
        fs::hard_link(&blob_a, &snap_a).unwrap();

        let permissions = blocked_scope.metadata().unwrap().permissions();
        fs::set_permissions(&blocked_scope, fs::Permissions::from_mode(0)).unwrap();
        let readable = fs::read_dir(&blocked_scope).is_ok();
        let result = reclaim_installed(&root, &scope_a, "models--o--alpha", "commit-a");
        fs::set_permissions(&blocked_scope, permissions).unwrap();
        if readable {
            return;
        }
        let consumed = result.unwrap();
        assert!(consumed.deferred);
        assert_eq!(consumed.complete_files, 1);
        assert_eq!(consumed.complete_bytes, b"unshared-alpha".len() as u64);
        assert_eq!(consumed.snapshot_files, 1);
        assert!(!blob_a.exists());
        assert!(!snap_a.exists());
    }

    #[test]
    fn record_installed_preserves_hardlinked_record_without_truncating() {
        let temp = tempfile::tempdir().unwrap();
        let root = root(temp.path());
        let scope = "2".repeat(64);
        let blob = root.join("blobs").join(&scope).join("sha256-bbb");
        let snap = root
            .join("repos")
            .join(&scope)
            .join("models--o--beta/snapshots/commit-b/payload");
        let rec = installed_directory(&root, &scope, "models--o--beta").join("commit-b");
        let external = temp.path().join("external-payload");
        for dir in [
            blob.parent().unwrap(),
            snap.parent().unwrap(),
            rec.parent().unwrap(),
        ] {
            fs::create_dir_all(dir).unwrap();
        }
        fs::write(root.join("version"), VERSION).unwrap();
        fs::write(&blob, b"beta-bytes").unwrap();
        fs::hard_link(&blob, &snap).unwrap();
        fs::write(&external, b"do-not-truncate").unwrap();
        fs::hard_link(&external, &rec).unwrap();

        let consumed = reclaim_installed(&root, &scope, "models--o--beta", "commit-b").unwrap();
        assert!(!consumed.deferred);
        assert_eq!(consumed.complete_files, 1);
        assert_eq!(consumed.complete_bytes, b"beta-bytes".len() as u64);
        assert_eq!(consumed.snapshot_files, 1);
        assert!(!blob.exists());
        assert!(!snap.exists());
        assert!(!rec.exists());
        assert_eq!(fs::read(&external).unwrap(), b"do-not-truncate");

        // Hardlinked existing install record must never be truncated or overwritten,
        // and remains discoverable across blob-lock deferral and cross-repo retry.
        let scope_a = "1".repeat(64);
        let scope_b = scope;
        let hardlinked_a_rec =
            installed_directory(&root, &scope_a, "models--o--alpha").join("commit-a");
        let external_a = temp.path().join("external-alpha");
        let blob_a2 = root.join("blobs").join(&scope_a).join("sha256-aaa2");
        let snap_a2 = root
            .join("repos")
            .join(&scope_a)
            .join("models--o--alpha/snapshots/commit-a/payload");
        let blob_b2 = root.join("blobs").join(&scope_b).join("sha256-bbb2");
        let snap_b2 = root
            .join("repos")
            .join(&scope_b)
            .join("models--o--beta/snapshots/commit-b2/payload");
        for dir in [
            hardlinked_a_rec.parent().unwrap(),
            blob_a2.parent().unwrap(),
            snap_a2.parent().unwrap(),
            blob_b2.parent().unwrap(),
            snap_b2.parent().unwrap(),
        ] {
            fs::create_dir_all(dir).unwrap();
        }
        fs::write(&blob_a2, b"deferred-alpha").unwrap();
        fs::hard_link(&blob_a2, &snap_a2).unwrap();
        fs::write(&external_a, b"do-not-truncate-deferred").unwrap();
        fs::hard_link(&external_a, &hardlinked_a_rec).unwrap();
        fs::write(&blob_b2, b"retry-beta").unwrap();
        fs::hard_link(&blob_b2, &snap_b2).unwrap();

        let blob_lock = crate::file_lock::FileLock::try_exclusive(
            &root.join("blobs").join(&scope_a).join("sha256-aaa2.lock"),
        )
        .unwrap()
        .unwrap();
        let deferred = reclaim_installed(&root, &scope_a, "models--o--alpha", "commit-a").unwrap();
        assert!(deferred.deferred);
        assert!(blob_a2.is_file());
        assert_eq!(fs::read(&external_a).unwrap(), b"do-not-truncate-deferred");
        drop(blob_lock);

        let retried = reclaim_installed(&root, &scope_b, "models--o--beta", "commit-b2").unwrap();
        assert!(!retried.deferred);
        assert_eq!(retried.complete_files, 2);
        assert_eq!(
            retried.complete_bytes,
            (b"deferred-alpha".len() + b"retry-beta".len()) as u64
        );
        assert!(!blob_a2.exists());
        assert!(!snap_a2.exists());
        assert!(!blob_b2.exists());
        assert!(!snap_b2.exists());
        assert_eq!(fs::read(&external_a).unwrap(), b"do-not-truncate-deferred");
    }

    #[cfg(unix)]
    #[test]
    fn deferred_cleanup_isolates_inaccessible_snapshot_dir_without_dropping_record() {
        use std::os::unix::fs::PermissionsExt;
        let temp = tempfile::tempdir().unwrap();
        let root = root(temp.path());
        let scope_a = "1".repeat(64);
        let scope_b = "2".repeat(64);
        let snapshots_a_parent = root
            .join("repos")
            .join(&scope_a)
            .join("models--o--alpha/snapshots");
        let snap_a_dir = snapshots_a_parent.join("commit-a");
        let rec_a = installed_directory(&root, &scope_a, "models--o--alpha").join("commit-a");
        let blob_b = root.join("blobs").join(&scope_b).join("sha256-bbb");
        let snap_b = root
            .join("repos")
            .join(&scope_b)
            .join("models--o--beta/snapshots/commit-b/payload");
        for dir in [
            &snap_a_dir,
            rec_a.parent().unwrap(),
            blob_b.parent().unwrap(),
            snap_b.parent().unwrap(),
        ] {
            fs::create_dir_all(dir).unwrap();
        }
        fs::write(root.join("version"), VERSION).unwrap();
        fs::write(snap_a_dir.join("payload"), b"alpha").unwrap();
        fs::write(&rec_a, b"commit-a").unwrap();
        fs::write(&blob_b, b"beta-bytes").unwrap();
        fs::hard_link(&blob_b, &snap_b).unwrap();

        let permissions = snapshots_a_parent.metadata().unwrap().permissions();
        fs::set_permissions(&snapshots_a_parent, fs::Permissions::from_mode(0)).unwrap();
        let readable = fs::symlink_metadata(&snap_a_dir).is_ok();
        let result = reclaim_installed(&root, &scope_b, "models--o--beta", "commit-b");
        fs::set_permissions(&snapshots_a_parent, permissions).unwrap();
        if readable {
            return;
        }
        let consumed = result.unwrap();
        assert!(consumed.deferred);
        assert_eq!(consumed.complete_files, 1);
        assert_eq!(consumed.complete_bytes, b"beta-bytes".len() as u64);
        assert_eq!(consumed.snapshot_files, 1);
        assert!(!blob_b.exists());
        assert!(!snap_b.exists());
        // Retry record and snapshot for inaccessible repo A must stay intact.
        assert!(rec_a.is_file());
        assert!(snap_a_dir.join("payload").is_file());
    }

    #[cfg(unix)]
    #[test]
    fn deferred_cleanup_isolates_nontarget_shared_blob_and_readonly_record() {
        use std::os::unix::fs::PermissionsExt;
        let temp = tempfile::tempdir().unwrap();
        let root = root(temp.path());
        let scope_a = "1".repeat(64);
        let scope_b = "2".repeat(64);
        let scope_c = "3".repeat(64);
        let scope_d = "4".repeat(64);

        // Repo A has a pending shared blob that forces remaining_snapshot_inodes,
        // which fails with PermissionDenied due to blocked scope C. Its install record
        // shares the same commit name and inode as Repo D's record to verify directory
        // identity prevents conflating cross-repository hardlinks.
        let blob_a = root.join("blobs").join(&scope_a).join("sha256-aaa");
        let snap_a = root
            .join("repos")
            .join(&scope_a)
            .join("models--o--alpha/snapshots/shared-commit/payload");
        let rec_a = installed_directory(&root, &scope_a, "models--o--alpha").join("shared-commit");
        let external_a = temp.path().join("installed-a");

        // Repo B has a pending commit whose installed/ directory is read-only,
        // so removing its retry record fails with PermissionDenied.
        let installed_b_dir = installed_directory(&root, &scope_b, "models--o--beta");
        let rec_b = installed_b_dir.join("commit-b");

        // Scope C is mode 000 so remaining_snapshot_inodes fails with PermissionDenied.
        let blocked_c = root.join("repos").join(&scope_c);

        // Repo D is the healthy requested commit with an unshared blob and an
        // identically named install record hardlinked to Repo A's record.
        let blob_d = root.join("blobs").join(&scope_d).join("sha256-ddd");
        let snap_d = root
            .join("repos")
            .join(&scope_d)
            .join("models--o--delta/snapshots/shared-commit/payload");
        let rec_d = installed_directory(&root, &scope_d, "models--o--delta").join("shared-commit");

        for dir in [
            blob_a.parent().unwrap(),
            snap_a.parent().unwrap(),
            rec_a.parent().unwrap(),
            &installed_b_dir,
            &blocked_c,
            blob_d.parent().unwrap(),
            snap_d.parent().unwrap(),
            rec_d.parent().unwrap(),
        ] {
            fs::create_dir_all(dir).unwrap();
        }
        fs::write(root.join("version"), VERSION).unwrap();
        fs::write(&blob_a, b"shared-alpha").unwrap();
        fs::hard_link(&blob_a, &snap_a).unwrap();
        fs::hard_link(&blob_a, &external_a).unwrap();
        fs::write(&rec_a, b"shared-commit").unwrap();
        fs::hard_link(&rec_a, &rec_d).unwrap();
        fs::write(&rec_b, b"commit-b").unwrap();
        fs::write(&blob_d, b"healthy-delta").unwrap();
        fs::hard_link(&blob_d, &snap_d).unwrap();

        let perms_c = blocked_c.metadata().unwrap().permissions();
        let perms_b = installed_b_dir.metadata().unwrap().permissions();
        fs::set_permissions(&blocked_c, fs::Permissions::from_mode(0)).unwrap();
        fs::set_permissions(&installed_b_dir, fs::Permissions::from_mode(0o555)).unwrap();
        let can_bypass = fs::read_dir(&blocked_c).is_ok()
            || fs::File::create(installed_b_dir.join("probe")).is_ok();
        let result = reclaim_installed(&root, &scope_d, "models--o--delta", "shared-commit");
        fs::set_permissions(&installed_b_dir, perms_b).unwrap();
        fs::set_permissions(&blocked_c, perms_c).unwrap();
        if can_bypass {
            return;
        }
        let consumed = result.unwrap();
        assert!(consumed.deferred);
        assert_eq!(consumed.complete_files, 1);
        assert_eq!(consumed.complete_bytes, b"healthy-delta".len() as u64);
        assert_eq!(consumed.snapshot_files, 1);
        assert!(!blob_d.exists());
        assert!(!snap_d.exists());
        // Unrelated repo A stayed deferred cleanly; repo B's read-only record stayed intact.
        assert!(blob_a.is_file());
        assert!(snap_a.is_file());
        assert!(rec_a.is_file());
        assert!(rec_b.is_file());
    }

    #[test]
    fn non_directory_snapshots_clear_install_records_and_do_not_latch_deferred() {
        let temporary = tempfile::tempdir().unwrap();
        let parent = temporary.path().join("cache");
        let root = root(&parent);
        fs::create_dir_all(root.join("blobs")).unwrap();
        fs::create_dir_all(root.join("repos")).unwrap();
        fs::write(root.join("version"), VERSION).unwrap();

        // Valid `..`-containing parent directories remain accepted while non-standard
        // roots and suffix traversals (`..`, `../v1`, `transport/hub/../hub/v1`) are rejected.
        assert!(real_transport_root(&parent).unwrap().is_some());
        assert!(is_real_transport_root(&root).unwrap());
        assert!(!is_real_transport_root(&parent).unwrap());
        assert!(!is_real_transport_root(&root.join("..")).unwrap());
        assert!(!is_real_transport_root(&root.join("../v1")).unwrap());
        assert!(!is_real_transport_root(&parent.join("transport/hub/../hub/v1")).unwrap());
        let sibling = temporary.path().join("sibling");
        fs::create_dir_all(&sibling).unwrap();
        let dotdot_parent = sibling.join("../cache");
        let dotdot_root = super::root(&dotdot_parent);
        assert!(real_transport_root(&dotdot_parent).unwrap().is_some());
        assert!(is_real_transport_root(&dotdot_root).unwrap());
        assert!(
            real_transport_root(&parent.join("transport/.."))
                .unwrap()
                .is_some()
        );
        let dotdot_models = temporary.path().join("models-dotdot");
        let dotdot_inspection = inspect(&dotdot_parent, &dotdot_models).unwrap();
        assert!(dotdot_inspection.transport.present);
        assert_eq!(dotdot_inspection.transport.marker, "valid");

        // File-typed parent paths return `Ok(false)` / `Ok(None)` instead of `NotADirectory`.
        let file_parent = temporary.path().join("not-a-dir-parent");
        fs::write(&file_parent, b"regular-file").unwrap();
        assert!(real_transport_root(&file_parent).unwrap().is_none());
        assert!(!is_real_transport_root(&super::root(&file_parent)).unwrap());
        let nested_under_file = file_parent.join("nested");
        assert!(real_transport_root(&nested_under_file).unwrap().is_none());
        assert!(!is_real_transport_root(&super::root(&nested_under_file)).unwrap());

        // `reclaim_installed` and `reclaim` operate normally through a `..`-containing parent.
        let scope_dotdot = "d".repeat(64);
        let blobs_dd = root.join("blobs").join(&scope_dotdot);
        let blob_dd = blobs_dd.join("etag-dd");
        let snap_dd = root
            .join("repos")
            .join(&scope_dotdot)
            .join("models--o--dd/snapshots/commit-dd/payload");
        fs::create_dir_all(&blobs_dd).unwrap();
        fs::create_dir_all(snap_dd.parent().unwrap()).unwrap();
        fs::write(&blob_dd, b"dotdot-installed").unwrap();
        fs::hard_link(&blob_dd, &snap_dd).unwrap();
        let consumed_dd =
            reclaim_installed(&dotdot_root, &scope_dotdot, "models--o--dd", "commit-dd").unwrap();
        assert!(!consumed_dd.deferred);
        assert_eq!(consumed_dd.complete_files, 1);
        assert_eq!(consumed_dd.snapshot_files, 1);
        assert!(!blob_dd.exists());
        assert!(!snap_dd.exists());
        let orphan_dd = blobs_dd.join("etag-orphan-dd");
        fs::write(&orphan_dd, b"dotdot-orphan").unwrap();
        let reclaimed_dd = reclaim(&dotdot_parent, &dotdot_models).unwrap();
        assert!(reclaimed_dd.present);
        assert_eq!(reclaimed_dd.complete_files, 1);
        assert!(!orphan_dd.exists());

        let scope_a = "a".repeat(64);
        let scope_b = "b".repeat(64);
        let scope_c = "c".repeat(64);

        // Repo A: regular file where `snapshots` directory would be.
        let repo_a = root.join("repos").join(&scope_a).join("models--o--alpha");
        fs::create_dir_all(&repo_a).unwrap();
        let file_snapshots_a = repo_a.join("snapshots");
        fs::write(&file_snapshots_a, b"not-a-dir").unwrap();
        let consumed_a =
            reclaim_installed(&root, &scope_a, "models--o--alpha", "commit-a").unwrap();
        assert!(!consumed_a.deferred);
        assert!(file_snapshots_a.is_file());
        assert!(!repo_a.join("installed/commit-a").exists());

        // Repo B: regular file where `snapshots/<commit>` directory would be.
        let repo_b = root.join("repos").join(&scope_b).join("models--o--beta");
        fs::create_dir_all(repo_b.join("snapshots")).unwrap();
        let file_commit_b = repo_b.join("snapshots/commit-b");
        fs::write(&file_commit_b, b"not-a-snapshot-dir").unwrap();
        let consumed_b = reclaim_installed(&root, &scope_b, "models--o--beta", "commit-b").unwrap();
        assert!(!consumed_b.deferred);
        assert!(file_commit_b.is_file());
        assert!(!repo_b.join("installed/commit-b").exists());

        // Subsequent install on unrelated healthy Repo C sees no stuck records and deferred == false.
        let blobs_c = root.join("blobs").join(&scope_c);
        let blob_c = blobs_c.join("etag-c");
        let snap_c = root
            .join("repos")
            .join(&scope_c)
            .join("models--o--gamma/snapshots/commit-c/payload");
        fs::create_dir_all(&blobs_c).unwrap();
        fs::create_dir_all(snap_c.parent().unwrap()).unwrap();
        fs::write(&blob_c, b"healthy-gamma").unwrap();
        fs::hard_link(&blob_c, &snap_c).unwrap();
        let consumed_c =
            reclaim_installed(&root, &scope_c, "models--o--gamma", "commit-c").unwrap();
        assert!(!consumed_c.deferred);
        assert_eq!(consumed_c.complete_files, 1);
        assert_eq!(consumed_c.snapshot_files, 1);
        assert!(!blob_c.exists());
        assert!(!snap_c.exists());

        // Stray regular file named like a 64-hex scope under `blobs/` is skipped without
        // stalling healthy repository reclamation.
        let stray_scope = "e".repeat(64);
        let stray_file = root.join("blobs").join(&stray_scope);
        fs::write(&stray_file, b"stray-blob-scope-file").unwrap();
        let healthy_scope = "f".repeat(64);
        let blobs_f = root.join("blobs").join(&healthy_scope);
        let blob_f = blobs_f.join("etag-f");
        let snap_f = root
            .join("repos")
            .join(&healthy_scope)
            .join("models--o--delta/snapshots/commit-f/payload");
        fs::create_dir_all(&blobs_f).unwrap();
        fs::create_dir_all(snap_f.parent().unwrap()).unwrap();
        fs::write(&blob_f, b"healthy-delta").unwrap();
        fs::hard_link(&blob_f, &snap_f).unwrap();
        let consumed_f =
            reclaim_installed(&root, &healthy_scope, "models--o--delta", "commit-f").unwrap();
        assert!(!consumed_f.deferred);
        assert_eq!(consumed_f.complete_files, 1);
        assert_eq!(consumed_f.snapshot_files, 1);
        assert!(!blob_f.exists());
        assert!(!snap_f.exists());
        assert!(stray_file.is_file());

        // Non-directory `blobs/` container surfaces an explicit `InvalidInput` error while
        // preserving snapshots rather than latching `deferred = true` silently.
        let bad_parent = temporary.path().join("bad-blobs-cache");
        let bad_root = super::root(&bad_parent);
        fs::create_dir_all(bad_root.join("repos")).unwrap();
        fs::write(bad_root.join("version"), VERSION).unwrap();
        fs::write(bad_root.join("blobs"), b"not-a-directory").unwrap();
        let bad_snap = bad_root
            .join("repos")
            .join(&healthy_scope)
            .join("models--o--delta/snapshots/commit-bad/payload");
        fs::create_dir_all(bad_snap.parent().unwrap()).unwrap();
        fs::write(&bad_snap, b"preserve-me").unwrap();
        let err = reclaim_installed(&bad_root, &healthy_scope, "models--o--delta", "commit-bad")
            .expect_err("non-directory blobs container must return an explicit error");
        let io_err = err
            .downcast_ref::<io::Error>()
            .expect("non-directory blobs container error must be io::Error");
        assert_eq!(io_err.kind(), io::ErrorKind::InvalidInput);
        assert!(bad_snap.is_file());
    }

    #[cfg(unix)]
    #[test]
    fn symlinked_snapshots_clear_install_records_without_touching_targets_or_latching_deferred() {
        let temporary = tempfile::tempdir().unwrap();
        let parent = temporary.path().join("cache");
        let root = root(&parent);
        fs::create_dir_all(root.join("blobs")).unwrap();
        fs::create_dir_all(root.join("repos")).unwrap();
        fs::write(root.join("version"), VERSION).unwrap();

        // Symlinked `transport/` must be rejected whether accessed directly, via `../v1`,
        // or through a `..`-containing parent path.
        let sym_parent = temporary.path().join("sym-parent");
        let ext_transport = temporary.path().join("ext-transport");
        fs::create_dir_all(ext_transport.join("hub/v1")).unwrap();
        fs::create_dir_all(&sym_parent).unwrap();
        std::os::unix::fs::symlink(&ext_transport, sym_parent.join("transport")).unwrap();
        let sym_root = sym_parent.join("transport/hub/v1");
        assert!(!is_real_transport_root(&sym_root).unwrap());
        assert!(!is_real_transport_root(&sym_root.join("../v1")).unwrap());
        assert!(!is_real_transport_root(&sym_root.join("..")).unwrap());
        let sym_dotdot_parent = parent.join("../sym-parent");
        assert!(real_transport_root(&sym_dotdot_parent).unwrap().is_none());
        assert!(!is_real_transport_root(&super::root(&sym_dotdot_parent)).unwrap());

        let scope_a = "1".repeat(64);
        let scope_b = "2".repeat(64);
        let scope_c = "3".repeat(64);

        // Repo A: symlinked `snapshots` container.
        let ext_a = temporary.path().join("ext-snap-container");
        fs::create_dir_all(ext_a.join("commit-a")).unwrap();
        fs::write(ext_a.join("commit-a/payload"), b"keep-a").unwrap();
        let repo_a = root.join("repos").join(&scope_a).join("models--o--alpha");
        fs::create_dir_all(&repo_a).unwrap();
        std::os::unix::fs::symlink(&ext_a, repo_a.join("snapshots")).unwrap();

        let consumed_a =
            reclaim_installed(&root, &scope_a, "models--o--alpha", "commit-a").unwrap();
        assert!(!consumed_a.deferred);
        assert!(ext_a.join("commit-a/payload").is_file());
        assert!(
            fs::symlink_metadata(repo_a.join("snapshots"))
                .unwrap()
                .file_type()
                .is_symlink()
        );
        assert!(!repo_a.join("installed/commit-a").exists());

        // Repo B: symlinked `snapshots/<commit>` directory.
        let ext_b = temporary.path().join("ext-snap-commit");
        fs::create_dir_all(&ext_b).unwrap();
        fs::write(ext_b.join("payload"), b"keep-b").unwrap();
        let repo_b = root.join("repos").join(&scope_b).join("models--o--beta");
        fs::create_dir_all(repo_b.join("snapshots")).unwrap();
        std::os::unix::fs::symlink(&ext_b, repo_b.join("snapshots/commit-b")).unwrap();

        let consumed_b = reclaim_installed(&root, &scope_b, "models--o--beta", "commit-b").unwrap();
        assert!(!consumed_b.deferred);
        assert!(ext_b.join("payload").is_file());
        assert!(
            fs::symlink_metadata(repo_b.join("snapshots/commit-b"))
                .unwrap()
                .file_type()
                .is_symlink()
        );
        assert!(!repo_b.join("installed/commit-b").exists());

        // Repo C: unrelated healthy install succeeds without deferred latching.
        let blobs_c = root.join("blobs").join(&scope_c);
        let blob_c = blobs_c.join("etag-c");
        let snap_c = root
            .join("repos")
            .join(&scope_c)
            .join("models--o--gamma/snapshots/commit-c/payload");
        fs::create_dir_all(&blobs_c).unwrap();
        fs::create_dir_all(snap_c.parent().unwrap()).unwrap();
        fs::write(&blob_c, b"healthy-gamma").unwrap();
        fs::hard_link(&blob_c, &snap_c).unwrap();

        let consumed_c =
            reclaim_installed(&root, &scope_c, "models--o--gamma", "commit-c").unwrap();
        assert!(!consumed_c.deferred);
        assert_eq!(consumed_c.complete_files, 1);
        assert_eq!(consumed_c.snapshot_files, 1);
        assert!(!blob_c.exists());
        assert!(!snap_c.exists());

        // Symlinked 64-hex scope entry under `blobs/` is skipped without touching its target
        // or stalling reclamation for unrelated healthy repositories.
        let ext_blob_scope = temporary.path().join("ext-blob-scope");
        fs::create_dir_all(&ext_blob_scope).unwrap();
        fs::write(ext_blob_scope.join("etag-ext"), b"keep-external-blob").unwrap();
        let sym_scope = "4".repeat(64);
        std::os::unix::fs::symlink(&ext_blob_scope, root.join("blobs").join(&sym_scope)).unwrap();
        let scope_d = "5".repeat(64);
        let blobs_d = root.join("blobs").join(&scope_d);
        let blob_d = blobs_d.join("etag-d");
        let snap_d = root
            .join("repos")
            .join(&scope_d)
            .join("models--o--delta/snapshots/commit-d/payload");
        fs::create_dir_all(&blobs_d).unwrap();
        fs::create_dir_all(snap_d.parent().unwrap()).unwrap();
        fs::write(&blob_d, b"healthy-delta").unwrap();
        fs::hard_link(&blob_d, &snap_d).unwrap();
        let consumed_d =
            reclaim_installed(&root, &scope_d, "models--o--delta", "commit-d").unwrap();
        assert!(!consumed_d.deferred);
        assert_eq!(consumed_d.complete_files, 1);
        assert_eq!(consumed_d.snapshot_files, 1);
        assert!(!blob_d.exists());
        assert!(!snap_d.exists());
        assert!(ext_blob_scope.join("etag-ext").is_file());
        assert!(
            fs::symlink_metadata(root.join("blobs").join(&sym_scope))
                .unwrap()
                .file_type()
                .is_symlink()
        );

        // Symlinked `blobs/` container surfaces an explicit `InvalidInput` error without
        // traversing or deleting external targets or snapshots.
        let sym_blobs_parent = temporary.path().join("sym-blobs-cache");
        let sym_blobs_root = super::root(&sym_blobs_parent);
        let ext_blobs_dir = temporary.path().join("ext-blobs-dir");
        fs::create_dir_all(&ext_blobs_dir).unwrap();
        fs::write(ext_blobs_dir.join("keep"), b"external").unwrap();
        fs::create_dir_all(sym_blobs_root.join("repos")).unwrap();
        fs::write(sym_blobs_root.join("version"), VERSION).unwrap();
        std::os::unix::fs::symlink(&ext_blobs_dir, sym_blobs_root.join("blobs")).unwrap();
        let preserved_snap = sym_blobs_root
            .join("repos")
            .join(&scope_d)
            .join("models--o--delta/snapshots/commit-sym/payload");
        fs::create_dir_all(preserved_snap.parent().unwrap()).unwrap();
        fs::write(&preserved_snap, b"keep-snap").unwrap();
        let err = reclaim_installed(&sym_blobs_root, &scope_d, "models--o--delta", "commit-sym")
            .expect_err("symlinked blobs container must return an explicit error");
        let io_err = err
            .downcast_ref::<io::Error>()
            .expect("symlinked blobs container error must be io::Error");
        assert_eq!(io_err.kind(), io::ErrorKind::InvalidInput);
        assert!(preserved_snap.is_file());
        assert!(ext_blobs_dir.join("keep").is_file());
    }

    #[cfg(windows)]
    #[test]
    fn snapshot_cleanup_does_not_follow_directory_symlinks() {
        let temp = tempfile::tempdir().unwrap();
        let snapshot = temp.path().join("snapshot");
        let target = temp.path().join("external");
        fs::create_dir(&snapshot).unwrap();
        fs::create_dir(&target).unwrap();
        fs::write(target.join("payload"), b"outside the snapshot").unwrap();
        let link = snapshot.join("directory-link");
        match std::os::windows::fs::symlink_dir(&target, &link) {
            Ok(()) => {}
            Err(error) if error.raw_os_error() == Some(1314) => return,
            Err(error) => panic!("{error}"),
        }
        remove_snapshot_tree(&snapshot).unwrap();
        assert_eq!(
            fs::read(target.join("payload")).unwrap(),
            b"outside the snapshot"
        );
    }
}

#[cfg(all(test, windows))]
mod windows_tests {
    use super::*;

    #[test]
    fn hardlinks_share_an_identity_and_are_counted_once() {
        let temporary = tempfile::tempdir().unwrap();
        let source = temporary.path().join("source");
        let alias = temporary.path().join("alias");
        fs::write(&source, b"content").unwrap();
        fs::hard_link(&source, &alias).unwrap();
        let source_metadata = fs::metadata(&source).unwrap();
        let alias_metadata = fs::metadata(&alias).unwrap();
        assert_eq!(
            identity(&source_metadata, &source),
            identity(&alias_metadata, &alias)
        );
        assert_eq!(identity_and_links(&source_metadata, &source).unwrap().1, 2);
        assert_eq!(unique_bytes(temporary.path()).unwrap(), 7);
    }
}
