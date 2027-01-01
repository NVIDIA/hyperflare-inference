/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Metadata-only Hugging Face HTTP Range acquisition for pre-download serving plans.

use flare_helios::core::{
    container,
    protection::{self, BodyStore, MemoryBodyStore},
    reader, schema,
};
use serde::Deserialize;
use sha2::{Digest as _, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
    time::Duration,
};

use crate::options::HubOptions;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

const DEFAULT_HF_ENDPOINT: &str = "https://huggingface.co";
const API_RESPONSE_LIMIT: u64 = 16 << 20;
const INITIAL_RANGE_BYTES: u64 = 64 << 10;
const LEGACY_HEADER_INSPECT_LIMIT: u64 = 256 << 10;
const COALESCE_GAP_BYTES: u64 = 16 << 10;
const MAX_REDIRECTS: usize = 6;
const MAX_SHORT_RANGE_CHUNKS: usize = 64;
const HTTP_TIMEOUT: Duration = Duration::from_secs(30);
const MAX_TOTAL_METADATA_BYTES: u64 = (schema::MAX_ENVELOPE as u64) + (schema::MAX_BODY as u64);
/// Upper bound on cumulative HTTP Range bytes a single `RangeClient` session may transfer:
/// container prefix + header (`8 + MAX_HEADER`), manifest (`MAX_ENVELOPE`), locations
/// (`MAX_BODY`), externalized signed metadata bodies (`MAX_TOTAL_METADATA_BYTES`), plus bounded
/// initial-window / coalescing slack.
const MAX_SESSION_METADATA_BYTES: u64 = 8
    + container::MAX_HEADER
    + (schema::MAX_ENVELOPE as u64)
    + (schema::MAX_BODY as u64)
    + MAX_TOTAL_METADATA_BYTES
    + (2 * INITIAL_RANGE_BYTES);

/// Return the byte length of inclusive range `[start, end]`, rejecting inverted bounds and
/// ranges that overflow `u64` or exceed `MAX_TOTAL_METADATA_BYTES`.
fn checked_inclusive_range_len(start: u64, end: u64) -> Result<u64> {
    if start > end {
        return Err("invalid HTTP Range bounds".into());
    }
    let len = end
        .checked_sub(start)
        .and_then(|delta| delta.checked_add(1))
        .ok_or("requested HTTP Range exceeds metadata safety limit")?;
    if len > MAX_TOTAL_METADATA_BYTES {
        return Err("requested HTTP Range exceeds metadata safety limit".into());
    }
    Ok(len)
}

/// Authenticated-ready metadata slices fetched via HTTP Range without downloading bulk weights.
pub struct RemoteCoreMetadata {
    endpoint: String,
    token: Option<String>,
    pub repository: String,
    pub revision: String,
    pub commit: String,
    pub filename: String,
    pub primary_size: u64,
    pub primary_tensors: BTreeMap<String, container::TensorSpan>,
    pub sibling_sizes: BTreeMap<String, u64>,
    pub manifest: Vec<u8>,
    pub locations: Vec<u8>,
    body_store: Option<Arc<dyn BodyStore>>,
    pub external_body_count: usize,
    pub metadata_bytes_transferred: u64,
}

impl RemoteCoreMetadata {
    /// Shared read-only store for externalized signed metadata bodies, or `None` when all bodies
    /// are inline in `manifest`.
    pub fn body_store(&self) -> Option<Arc<dyn BodyStore>> {
        self.body_store.clone()
    }

    /// Resolve exact full-file download bytes and file count for the primary container plus all
    /// required same-repository and external-repository companion files.
    ///
    /// Fails closed when any required companion is absent from its revision listing, when an
    /// external repository revision cannot be fetched, or when an external commit mismatches.
    pub fn download_closure(
        &self,
        companions: &[flare_helios::runtime_core::CompanionFile],
    ) -> Result<(u64, usize)> {
        let prefix = self
            .filename
            .rsplit_once('/')
            .map_or("", |(dir, _)| dir);
        let mut total_bytes = self.primary_size;
        let mut file_count = 1usize;
        let mut seen: BTreeSet<(String, String, String)> = BTreeSet::new();
        seen.insert((
            self.repository.clone(),
            self.commit.to_ascii_lowercase(),
            self.filename.clone(),
        ));
        let mut external_siblings: BTreeMap<(String, String), BTreeMap<String, u64>> =
            BTreeMap::new();
        let mut client: Option<RangeClient<'_>> = None;

        for companion in companions {
            super::validate_relative(&companion.relative)?;
            let (target_repo, target_commit, remote_path, bytes) = match &companion
                .external_repository
            {
                None => {
                    let repo_path = if prefix.is_empty() {
                        companion.relative.clone()
                    } else {
                        format!("{prefix}/{}", companion.relative)
                    };
                    let bytes = self
                        .sibling_sizes
                        .get(&repo_path)
                        .copied()
                        .ok_or_else(|| {
                            format!(
                                "remote revision is missing companion file {repo_path:?} required by the selected deployment"
                            )
                        })?;
                    (
                        self.repository.clone(),
                        self.commit.to_ascii_lowercase(),
                        repo_path,
                        bytes,
                    )
                }
                Some((ext_repo, ext_commit)) => {
                    super::validate_commit(ext_commit)?;
                    let target_repo = if ext_repo.is_empty() {
                        self.repository.as_str()
                    } else {
                        if !schema::is_valid_repository_id(ext_repo) {
                            return Err(format!(
                                "invalid external repository identifier {ext_repo:?}"
                            )
                            .into());
                        }
                        ext_repo.as_str()
                    };
                    let normalized_commit = ext_commit.to_ascii_lowercase();
                    let bytes = if target_repo == self.repository
                        && normalized_commit == self.commit.to_ascii_lowercase()
                    {
                        self.sibling_sizes
                            .get(&companion.relative)
                            .copied()
                            .ok_or_else(|| {
                                format!(
                                    "remote revision is missing companion file {:?} required by the selected deployment",
                                    companion.relative
                                )
                            })?
                    } else {
                        let key = (target_repo.to_owned(), normalized_commit.clone());
                        if !external_siblings.contains_key(&key) {
                            let http = client.get_or_insert_with(|| {
                                RangeClient::new(&self.endpoint, self.token.as_deref())
                            });
                            let info = match http.get_revision_json(target_repo, ext_commit)? {
                                Ok(info) => info,
                                Err(status) => {
                                    return Err(
                                        http_status_error(target_repo, ext_commit, status).into()
                                    );
                                }
                            };
                            super::validate_commit(&info.sha)?;
                            if !info.sha.eq_ignore_ascii_case(ext_commit) {
                                return Err(format!(
                                    "external repository {target_repo}@{ext_commit} resolved to unexpected commit {}",
                                    info.sha
                                )
                                .into());
                            }
                            external_siblings.insert(key.clone(), sibling_sizes_from_info(&info));
                        }
                        external_siblings[&key]
                            .get(&companion.relative)
                            .copied()
                            .ok_or_else(|| {
                                format!(
                                    "remote external repository {target_repo}@{ext_commit} is missing companion file {:?} required by the selected deployment",
                                    companion.relative
                                )
                            })?
                    };
                    (
                        target_repo.to_owned(),
                        normalized_commit,
                        companion.relative.clone(),
                        bytes,
                    )
                }
            };
            if seen.insert((target_repo, target_commit, remote_path)) {
                file_count += 1;
                total_bytes = total_bytes
                    .checked_add(bytes)
                    .ok_or("download closure size overflow")?;
            }
        }
        Ok((total_bytes, file_count))
    }
}

fn sibling_sizes_from_info(info: &RevisionResponse) -> BTreeMap<String, u64> {
    let mut sibling_sizes = BTreeMap::new();
    for sibling in &info.siblings {
        if let Some(size) = sibling.lfs.as_ref().map(|lfs| lfs.size).or(sibling.size) {
            sibling_sizes.insert(sibling.rfilename.clone(), size);
        }
    }
    sibling_sizes
}

#[derive(Deserialize)]
struct RevisionResponse {
    sha: String,
    #[serde(default)]
    siblings: Vec<SiblingEntry>,
}

#[derive(Deserialize)]
struct SiblingEntry {
    rfilename: String,
    #[serde(default)]
    size: Option<u64>,
    #[serde(default)]
    lfs: Option<SiblingLfs>,
}

#[derive(Deserialize)]
struct SiblingLfs {
    size: u64,
}

/// Resolve a Hugging Face repository reference and fetch only primary metadata tensors via HTTP Range.
pub fn fetch_remote_metadata(
    source: &str,
    options: &HubOptions,
    gpu_count: usize,
) -> Result<RemoteCoreMetadata> {
    let (repo_id, revision, effective_options, fallback_max_tp) =
        super::resolve_source_target(source, options, gpu_count)?;
    let access_token = super::token(&effective_options)?;
    fetch_remote_metadata_at(
        DEFAULT_HF_ENDPOINT,
        repo_id,
        &revision,
        fallback_max_tp,
        effective_options.filename.as_deref(),
        access_token.as_deref(),
    )
}

/// Fetch primary metadata tensors via HTTP Range from a specific Hub-compatible endpoint.
pub fn fetch_remote_metadata_at(
    endpoint: &str,
    repo_id: &str,
    revision: &str,
    fallback_max_tp: usize,
    requested_filename: Option<&str>,
    token: Option<&str>,
) -> Result<RemoteCoreMetadata> {
    if !schema::is_valid_repository_id(repo_id) {
        return Err("expected a Hugging Face repository as ORG/NAME".into());
    }
    super::validate_relative(revision)?;
    if let Some(filename) = requested_filename {
        super::choose_file([], Some(filename))?;
    }
    let endpoint = endpoint.trim_end_matches('/');
    let mut client = RangeClient::new(endpoint, token);

    let (resolved_revision, info) =
        client.fetch_revision_info(repo_id, revision, fallback_max_tp)?;
    super::validate_commit(&info.sha)?;

    let sibling_sizes = sibling_sizes_from_info(&info);
    let filename = super::choose_file(
        info.siblings.into_iter().map(|s| s.rfilename),
        requested_filename,
    )?;
    let known_primary_size = sibling_sizes.get(&filename).copied();
    let resolve_url = format!(
        "{endpoint}/{repo_id}/resolve/{}/{}",
        info.sha,
        encode_path(&filename)
    );

    // Fetch prefix + header in one bounded Range request when file size is known.
    let initial_end = match known_primary_size {
        Some(0) => return Err(format!("remote core {filename} is empty").into()),
        Some(size) => size.min(INITIAL_RANGE_BYTES) - 1,
        None => 7,
    };
    let (mut initial_buf, reported_total) = client.get_range_exact(&resolve_url, 0, initial_end)?;
    let primary_size = reported_total
        .or(known_primary_size)
        .ok_or("remote server omitted total file size in Content-Range")?;
    let prefix: [u8; 8] = initial_buf
        .get(0..8)
        .and_then(|slice| slice.try_into().ok())
        .ok_or("remote core file is shorter than an 8-byte safetensors prefix")?;
    let header_len = u64::from_le_bytes(prefix);
    if header_len == 0 || header_len > container::MAX_HEADER {
        return Err("invalid remote core header length".into());
    }
    let data_start = header_len
        .checked_add(8)
        .ok_or("remote core header length overflow")?;
    if data_start > primary_size {
        return Err("remote core header exceeds file size".into());
    }
    let data_start_usize = usize::try_from(data_start)
        .map_err(|_| "remote core header exceeds addressable memory")?;
    if header_len % container::ALIGNMENT != container::ALIGNMENT - 8 {
        if (initial_buf.len() as u64) < data_start && data_start <= LEGACY_HEADER_INSPECT_LIMIT {
            let missing_start = initial_buf.len() as u64;
            let (rest, _) = client.get_range_exact(&resolve_url, missing_start, data_start - 1)?;
            initial_buf.extend_from_slice(&rest);
        }
        if let Some(header_slice) = initial_buf.get(8..data_start_usize)
            && let Some(err) = non_payload_format_error(header_slice)
        {
            return Err(err.into());
        }
        return Err("invalid remote core header length".into());
    }
    if (initial_buf.len() as u64) < data_start {
        let missing_start = initial_buf.len() as u64;
        let (rest, _) = client.get_range_exact(&resolve_url, missing_start, data_start - 1)?;
        initial_buf.extend_from_slice(&rest);
    }
    let header_bytes = initial_buf
        .get(8..data_start_usize)
        .ok_or("remote core header range response was shorter than declared")?;
    let parsed = match container::parse_header(header_bytes, data_start, primary_size) {
        Ok(parsed) => parsed,
        Err(err) => {
            if let Some(format_err) = non_payload_format_error(header_bytes) {
                return Err(format_err.into());
            }
            return Err(err.into());
        }
    };
    if parsed.format != container::PAYLOAD_FORMAT {
        return Err(format!(
            "remote planning supports payload-format cores only (found format {:?})",
            parsed.format
        )
        .into());
    }

    let manifest_span = *parsed
        .tensors
        .get(reader::MANIFEST)
        .ok_or("remote core lacks flare.manifest metadata tensor")?;
    let locations_span = *parsed
        .tensors
        .get(reader::LOCATIONS)
        .ok_or("remote core lacks flare.locations metadata tensor")?;
    if manifest_span.len == 0 || manifest_span.len > schema::MAX_ENVELOPE as u64 {
        return Err("remote flare.manifest length exceeds its limit".into());
    }
    if locations_span.len == 0 || locations_span.len > schema::MAX_BODY as u64 {
        return Err("remote flare.locations length exceeds its limit".into());
    }

    let fetched_pair = fetch_spans(
        &mut client,
        &resolve_url,
        &initial_buf,
        parsed.data_start,
        &[manifest_span, locations_span],
    )?;
    let manifest = fetched_pair[0].clone();
    let locations = fetched_pair[1].clone();

    // Fetch any externalized zstd-compressed body tensors referenced by the envelope.
    let envelope = protection::envelope(&manifest).map_err(|e| e.to_string())?;
    let needed_external = protection::external_body_refs(&envelope).map_err(|e| e.to_string())?;

    let mut external_bodies = Vec::with_capacity(needed_external.len());
    if !needed_external.is_empty() {
        let mut digests = Vec::with_capacity(needed_external.len());
        let mut spans = Vec::with_capacity(needed_external.len());
        let mut total_ext = 0u64;
        for (digest, stored_nbytes) in needed_external {
            let tensor_name = reader::external_body_tensor(&digest);
            let span = *parsed.tensors.get(&tensor_name).ok_or_else(|| {
                format!("remote core lacks external metadata tensor {tensor_name}")
            })?;
            if span.len != stored_nbytes {
                return Err(format!(
                    "remote external metadata tensor {tensor_name} length differs from declaration"
                )
                .into());
            }
            total_ext = total_ext
                .checked_add(stored_nbytes)
                .ok_or("external metadata size overflow")?;
            if total_ext > MAX_TOTAL_METADATA_BYTES {
                return Err("remote external metadata bodies exceed bounded transfer limit".into());
            }
            digests.push(digest);
            spans.push(span);
        }
        let fetched_ext = fetch_spans(
            &mut client,
            &resolve_url,
            &initial_buf,
            parsed.data_start,
            &spans,
        )?;
        for (digest, bytes) in digests.into_iter().zip(fetched_ext) {
            let actual = Sha256::digest(&bytes);
            if actual.as_slice() != digest.as_slice() {
                return Err(
                    "remote external metadata body digest does not match its signed declaration"
                        .into(),
                );
            }
            external_bodies.push((digest, bytes));
        }
    }

    let external_body_count = external_bodies.len();
    let body_store: Option<Arc<dyn BodyStore>> = if external_bodies.is_empty() {
        None
    } else {
        Some(Arc::new(MemoryBodyStore::from_entries(external_bodies)))
    };

    Ok(RemoteCoreMetadata {
        endpoint: endpoint.to_owned(),
        token: token.map(str::to_owned),
        repository: repo_id.to_owned(),
        revision: resolved_revision,
        commit: info.sha,
        filename,
        primary_size,
        primary_tensors: parsed.tensors,
        sibling_sizes,
        manifest,
        locations,
        body_store,
        external_body_count,
        metadata_bytes_transferred: client.bytes_received,
    })
}

fn non_payload_format_error(header_bytes: &[u8]) -> Option<String> {
    if header_bytes.contains(&0) {
        return None;
    }
    let root: serde_json::Value = serde_json::from_slice(header_bytes).ok()?;
    let format = root
        .get("__metadata__")
        .and_then(|v| v.get("format"))
        .and_then(|v| v.as_str());
    match format {
        Some(container::PAYLOAD_FORMAT) => None,
        Some(other) => Some(format!(
            "remote planning supports payload-format cores only (found format {other:?})"
        )),
        None => Some(
            "remote planning supports payload-format cores only (header lacks __metadata__.format)"
                .into(),
        ),
    }
}

/// Fetch `spans` (in container data-relative coordinates), reusing `initial_buf` and coalescing
/// nearby ranges separated by at most `COALESCE_GAP_BYTES`.
fn fetch_spans(
    client: &mut RangeClient<'_>,
    url: &str,
    initial_buf: &[u8],
    data_start: u64,
    spans: &[container::TensorSpan],
) -> Result<Vec<Vec<u8>>> {
    let mut results: Vec<Option<Vec<u8>>> = vec![None; spans.len()];
    let mut missing: Vec<(usize, u64, u64)> = Vec::new();
    let initial_len = initial_buf.len() as u64;

    for (idx, span) in spans.iter().enumerate() {
        let start = data_start
            .checked_add(span.offset)
            .ok_or("remote tensor offset overflow")?;
        let end = start
            .checked_add(span.len)
            .ok_or("remote tensor end overflow")?;
        if span.len == 0 {
            results[idx] = Some(Vec::new());
            continue;
        }
        if end <= initial_len {
            let start_usize =
                usize::try_from(start).map_err(|_| "remote tensor offset exceeds memory")?;
            let end_usize =
                usize::try_from(end).map_err(|_| "remote tensor end exceeds memory")?;
            let slice = initial_buf
                .get(start_usize..end_usize)
                .ok_or("remote tensor slice exceeds initial buffer")?;
            results[idx] = Some(slice.to_vec());
        } else {
            missing.push((idx, start, end));
        }
    }

    if missing.is_empty() {
        return Ok(results.into_iter().map(Option::unwrap).collect());
    }

    missing.sort_by_key(|&(_, start, _)| start);
    let mut groups: Vec<Vec<(usize, u64, u64)>> = Vec::new();
    for item in missing {
        if let Some(group) = groups.last_mut() {
            let group_start = group[0].1;
            let group_end = group.iter().map(|&(_, _, e)| e).max().unwrap();
            let candidate_end = group_end.max(item.2);
            if item.1 <= group_end.saturating_add(COALESCE_GAP_BYTES)
                && candidate_end.saturating_sub(group_start) <= MAX_TOTAL_METADATA_BYTES
            {
                group.push(item);
                continue;
            }
        }
        groups.push(vec![item]);
    }

    for group in groups {
        let fetch_start = group[0].1;
        let fetch_end = group.iter().map(|&(_, _, e)| e).max().unwrap();
        let inclusive_end = fetch_end
            .checked_sub(1)
            .ok_or("invalid HTTP Range bounds")?;
        let (chunk, _) = client.get_range_exact(url, fetch_start, inclusive_end)?;
        for (idx, start, end) in group {
            let rel_start = usize::try_from(start - fetch_start)
                .map_err(|_| "remote tensor slice offset overflow")?;
            let rel_end = usize::try_from(end - fetch_start)
                .map_err(|_| "remote tensor slice end overflow")?;
            let slice = chunk
                .get(rel_start..rel_end)
                .ok_or("remote HTTP Range response did not cover the requested span")?;
            results[idx] = Some(slice.to_vec());
        }
    }

    Ok(results.into_iter().map(Option::unwrap).collect())
}

struct RangeClient<'a> {
    agent: ureq::Agent,
    endpoint: &'a str,
    token: Option<&'a str>,
    resolved_urls: BTreeMap<String, String>,
    bytes_received: u64,
    max_total_bytes: u64,
}

impl<'a> RangeClient<'a> {
    fn new(endpoint: &'a str, token: Option<&'a str>) -> Self {
        let agent = ureq::Agent::config_builder()
            .http_status_as_error(false)
            .max_redirects(0)
            .timeout_global(Some(HTTP_TIMEOUT))
            .build()
            .into();
        Self {
            agent,
            endpoint,
            token,
            resolved_urls: BTreeMap::new(),
            bytes_received: 0,
            max_total_bytes: MAX_SESSION_METADATA_BYTES,
        }
    }

    #[cfg(test)]
    fn with_max_total_bytes(mut self, max_total_bytes: u64) -> Self {
        self.max_total_bytes = max_total_bytes;
        self
    }

    fn ensure_transfer_budget(&self, additional_bytes: u64) -> Result<()> {
        let remaining = self.max_total_bytes.saturating_sub(self.bytes_received);
        if additional_bytes > remaining {
            return Err("cumulative HTTP Range metadata transfer exceeds safety limit".into());
        }
        Ok(())
    }

    fn fetch_revision_info(
        &mut self,
        repo_id: &str,
        revision: &str,
        fallback_max_tp: usize,
    ) -> Result<(String, RevisionResponse)> {
        match self.get_revision_json(repo_id, revision)? {
            Ok(info) => Ok((revision.to_owned(), info)),
            Err(404) if super::tp_revision_alias(revision) => {
                for alias in flare_helios::runtime_core::policy::hub_revision_fallbacks(
                    revision,
                    fallback_max_tp,
                ) {
                    match self.get_revision_json(repo_id, &alias)? {
                        Ok(info) => return Ok((alias, info)),
                        Err(404) => continue,
                        Err(status) => {
                            return Err(http_status_error(repo_id, &alias, status).into());
                        }
                    }
                }
                Err(http_status_error(repo_id, revision, 404).into())
            }
            Err(status) => Err(http_status_error(repo_id, revision, status).into()),
        }
    }

    fn get_revision_json(
        &mut self,
        repo_id: &str,
        revision: &str,
    ) -> Result<std::result::Result<RevisionResponse, u16>> {
        let original_url = format!(
            "{}/api/models/{repo_id}/revision/{}?blobs=true",
            self.endpoint,
            encode_segment(revision)
        );
        let mut current = original_url.clone();
        for _ in 0..=MAX_REDIRECTS {
            let mut req = self
                .agent
                .get(&current)
                .header("User-Agent", "flare")
                .header("Accept", "application/json");
            if let Some(token) = self.token
                && super::authenticated_redirect(&original_url, &current)
            {
                req = req.header("Authorization", &format!("Bearer {token}"));
            }
            let mut response = req.call().map_err(|e| {
                format!("failed to contact Hugging Face for {repo_id}@{revision}: {e}")
            })?;
            let status = response.status().as_u16();
            if matches!(status, 301 | 302 | 307 | 308) {
                let location = response
                    .headers()
                    .get("location")
                    .and_then(|v| v.to_str().ok())
                    .ok_or("remote server sent a redirect without a Location header")?;
                let next = super::redirect_target(&current, location)
                    .ok_or("remote server redirected to an unsupported target")?;
                if !super::authenticated_redirect(&original_url, &next) {
                    return Err("remote Hub API redirected to a different origin".into());
                }
                current = next;
                continue;
            }
            if status != 200 {
                return Ok(Err(status));
            }
            let body = response
                .body_mut()
                .with_config()
                .limit(API_RESPONSE_LIMIT)
                .read_to_vec()
                .map_err(|e| {
                    format!("failed to read revision metadata for {repo_id}@{revision}: {e}")
                })?;
            let parsed: RevisionResponse = serde_json::from_slice(&body).map_err(|e| {
                format!("invalid Hugging Face revision response for {repo_id}@{revision}: {e}")
            })?;
            return Ok(Ok(parsed));
        }
        Err(format!("too many HTTP redirects while querying {repo_id}@{revision}").into())
    }

    /// Fetch the exact inclusive byte range `[start, end]`, continuing across RFC 9110 short
    /// `206 Partial Content` responses up to a bounded chunk limit.
    fn get_range_exact(
        &mut self,
        original_url: &str,
        start: u64,
        end: u64,
    ) -> Result<(Vec<u8>, Option<u64>)> {
        let expected_len = checked_inclusive_range_len(start, end)?;
        self.ensure_transfer_budget(expected_len)?;
        let mut out = Vec::with_capacity(
            usize::try_from(expected_len).map_err(|_| "requested HTTP Range exceeds memory")?,
        );
        let mut cursor = start;
        let mut observed_total: Option<u64> = None;

        for _ in 0..MAX_SHORT_RANGE_CHUNKS {
            let (chunk, chunk_total) = self.get_range_once(original_url, cursor, end)?;
            if chunk.is_empty() {
                return Err("remote server returned an empty HTTP 206 Partial Content chunk".into());
            }
            if let Some(total) = chunk_total {
                if let Some(prev) = observed_total
                    && prev != total
                {
                    return Err(format!(
                        "remote server reported inconsistent total size across HTTP Range responses ({prev} vs {total})"
                    )
                    .into());
                }
                observed_total = Some(total);
            }
            cursor = cursor
                .checked_add(chunk.len() as u64)
                .ok_or("HTTP Range cursor overflow")?;
            out.extend_from_slice(&chunk);
            if cursor > end {
                break;
            }
        }
        if out.len() as u64 != expected_len {
            return Err(format!(
                "remote server sent too many short HTTP 206 Partial Content chunks for bytes={start}-{end} (received {} of {expected_len} bytes)",
                out.len()
            )
            .into());
        }
        Ok((out, observed_total))
    }

    fn get_range_once(
        &mut self,
        original_url: &str,
        start: u64,
        end: u64,
    ) -> Result<(Vec<u8>, Option<u64>)> {
        let expected_max = checked_inclusive_range_len(start, end)?;
        self.ensure_transfer_budget(expected_max)?;
        if let Some(cached) = self.resolved_urls.get(original_url).cloned() {
            match self.get_range_from(original_url, &cached, start, end, true)? {
                Some(result) => return Ok(result),
                None => {
                    // Presigned redirect URL expired; evict and re-resolve once from origin.
                    self.resolved_urls.remove(original_url);
                }
            }
        }
        match self.get_range_from(original_url, original_url, start, end, false)? {
            Some(result) => Ok(result),
            None => Err(format!("HTTP Range request failed for {original_url}").into()),
        }
    }

    fn get_range_from(
        &mut self,
        original_url: &str,
        initial_url: &str,
        start: u64,
        end: u64,
        allow_expired_redirect_refresh: bool,
    ) -> Result<Option<(Vec<u8>, Option<u64>)>> {
        let mut current = initial_url.to_owned();
        let range_header = format!("bytes={start}-{end}");

        for _ in 0..=MAX_REDIRECTS {
            let mut req = self
                .agent
                .get(&current)
                .header("User-Agent", "flare")
                .header("Range", &range_header)
                .header("Accept-Encoding", "identity");
            if let Some(token) = self.token
                && super::authenticated_redirect(original_url, &current)
            {
                req = req.header("Authorization", &format!("Bearer {token}"));
            }
            let mut response = req
                .call()
                .map_err(|e| format!("HTTP Range request failed for {original_url}: {e}"))?;
            let status = response.status().as_u16();

            if matches!(status, 301 | 302 | 303 | 307 | 308) {
                let location = response
                    .headers()
                    .get("location")
                    .and_then(|v| v.to_str().ok())
                    .ok_or("remote server sent a redirect without a Location header")?;
                current = super::redirect_target(&current, location)
                    .ok_or("remote server redirected to an unsupported target")?;
                continue;
            }
            if allow_expired_redirect_refresh && matches!(status, 401 | 403 | 410) {
                return Ok(None);
            }
            if status == 200 {
                // Refuse to drain an unbounded 200 OK body that could be hundreds of gigabytes.
                return Err(
                    "remote server ignored HTTP Range request (returned HTTP 200 instead of 206 Partial Content); refusing full file download"
                        .into(),
                );
            }
            if matches!(status, 401 | 403) {
                return Err(format!(
                    "HTTP {status}: remote core requires authentication or repository access approval; configure HF_TOKEN or --token-file"
                )
                .into());
            }
            if status == 404 {
                return Err(
                    format!("HTTP 404: remote core file not found at {original_url}").into(),
                );
            }
            if status == 416 {
                return Err(format!(
                    "HTTP 416: remote server rejected byte range {range_header} (file may be truncated)"
                )
                .into());
            }
            if status != 206 {
                return Err(format!(
                    "unexpected HTTP {status} for Range {range_header} at {original_url}"
                )
                .into());
            }

            let content_range = response
                .headers()
                .get("content-range")
                .and_then(|v| v.to_str().ok())
                .ok_or("remote server returned HTTP 206 without a Content-Range header")?
                .to_owned();
            let (first, last, total) = super::parse_content_range_optional(&content_range)
                .ok_or_else(|| format!("malformed Content-Range header {content_range:?}"))?;
            if first != start || last < first || last > end || total.is_some_and(|t| last >= t) {
                return Err(format!(
                    "remote server returned Content-Range {content_range:?} incompatible with requested {range_header}"
                )
                .into());
            }
            let expected_len = checked_inclusive_range_len(first, last).map_err(|_| {
                format!(
                    "remote server returned Content-Range {content_range:?} exceeding metadata safety limit"
                )
            })?;
            self.ensure_transfer_budget(expected_len)?;
            let read_limit = expected_len
                .checked_add(1)
                .ok_or("remote server returned HTTP 206 Content-Range length overflow")?;
            let bytes = response
                .body_mut()
                .with_config()
                .limit(read_limit)
                .read_to_vec()
                .map_err(|e| format!("failed to read HTTP Range body: {e}"))?;
            if bytes.len() as u64 != expected_len {
                return Err(format!(
                    "remote server returned {} bytes for Content-Range {content_range:?} (expected {expected_len})",
                    bytes.len()
                )
                .into());
            }
            self.bytes_received = self
                .bytes_received
                .checked_add(bytes.len() as u64)
                .ok_or("cumulative HTTP Range metadata transfer overflow")?;
            if current != original_url {
                self.resolved_urls.insert(original_url.to_owned(), current);
            }
            return Ok(Some((bytes, total)));
        }

        Err(format!("too many HTTP redirects while fetching {original_url}").into())
    }
}

fn http_status_error(repo_id: &str, revision: &str, status: u16) -> String {
    match status {
        401 | 403 => format!(
            "HTTP {status}: repository {repo_id}@{revision} is private, gated, or requires authentication; configure HF_TOKEN or --token-file"
        ),
        404 => format!("HTTP 404: repository or revision {repo_id}@{revision} was not found"),
        _ => format!("HTTP {status} while querying Hugging Face for {repo_id}@{revision}"),
    }
}

fn encode_segment(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for byte in value.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b'~') {
            out.push(byte as char);
        } else {
            out.push_str(&format!("%{byte:02X}"));
        }
    }
    out
}

fn encode_path(path: &str) -> String {
    path.split('/')
        .map(encode_segment)
        .collect::<Vec<_>>()
        .join("/")
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{BufRead, BufReader, Write};
    use std::net::TcpListener;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    struct RangeTestServer {
        endpoint: String,
        range_hits: Arc<AtomicUsize>,
        stop: Arc<AtomicBool>,
        handle: Option<std::thread::JoinHandle<()>>,
    }

    impl Drop for RangeTestServer {
        fn drop(&mut self) {
            self.stop.store(true, Ordering::Relaxed);
            if let Some(addr) = self.endpoint.strip_prefix("http://") {
                let _ = std::net::TcpStream::connect(addr);
            }
            if let Some(handle) = self.handle.take() {
                let _ = handle.join();
            }
        }
    }

    fn start_range_server(
        repo: &str,
        revision: &str,
        commit: &str,
        filename: &str,
        primary_bytes: Vec<u8>,
        max_chunk: Option<u64>,
        bad_total_offset: bool,
    ) -> RangeTestServer {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let endpoint = format!("http://{addr}");
        let range_hits = Arc::new(AtomicUsize::new(0));
        let stop = Arc::new(AtomicBool::new(false));

        let repo = repo.to_owned();
        let revision = revision.to_owned();
        let commit = commit.to_owned();
        let filename = filename.to_owned();
        let primary_bytes = Arc::new(primary_bytes);
        let range_hits_bg = Arc::clone(&range_hits);
        let stop_bg = Arc::clone(&stop);

        let handle = std::thread::spawn(move || {
            for stream in listener.incoming() {
                if stop_bg.load(Ordering::Relaxed) {
                    break;
                }
                let Ok(mut stream) = stream else { break };
                let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut request_line = String::new();
                if reader.read_line(&mut request_line).unwrap_or(0) == 0 {
                    continue;
                }
                let path = request_line
                    .split_whitespace()
                    .nth(1)
                    .unwrap_or("")
                    .to_owned();
                let mut range_hdr: Option<String> = None;
                loop {
                    let mut line = String::new();
                    if reader.read_line(&mut line).unwrap_or(0) == 0
                        || line == "\r\n"
                        || line == "\n"
                    {
                        break;
                    }
                    if let Some((k, v)) = line.split_once(':')
                        && k.eq_ignore_ascii_case("range")
                    {
                        range_hdr = Some(v.trim().to_owned());
                    }
                }

                let api_path = format!("/api/models/{repo}/revision/{revision}?blobs=true");
                let resolve_path = format!("/{repo}/resolve/{commit}/{}", encode_path(&filename));

                if path == api_path {
                    let body = serde_json::json!({
                        "sha": commit,
                        "siblings": [{
                            "rfilename": filename,
                            "size": primary_bytes.len() as u64,
                            "lfs": { "size": primary_bytes.len() as u64 }
                        }]
                    })
                    .to_string();
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        body.len(),
                        body
                    );
                    let _ = stream.write_all(resp.as_bytes());
                } else if path == resolve_path {
                    let total = primary_bytes.len() as u64;
                    let Some(range) = range_hdr.as_deref().and_then(|h| h.strip_prefix("bytes="))
                    else {
                        let _ = stream.write_all(
                            b"HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                        );
                        continue;
                    };
                    let (s, e) = range.split_once('-').unwrap();
                    let start: u64 = s.parse().unwrap();
                    let mut end: u64 = e.parse::<u64>().unwrap().min(total - 1);
                    if let Some(cap) = max_chunk {
                        end = end.min(start + cap - 1);
                    }
                    let slice = &primary_bytes[start as usize..=end as usize];
                    range_hits_bg.fetch_add(1, Ordering::Relaxed);
                    let reported_total = if bad_total_offset { end } else { total };
                    let header = format!(
                        "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {start}-{end}/{reported_total}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        slice.len()
                    );
                    let _ = stream.write_all(header.as_bytes());
                    let _ = stream.write_all(slice);
                } else {
                    let _ = stream.write_all(
                        b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                    );
                }
            }
        });

        RangeTestServer {
            endpoint,
            range_hits,
            stop,
            handle: Some(handle),
        }
    }

    fn minimal_payload_container_with_layout(gap_between_metadata: u64) -> Vec<u8> {
        let manifest_env = flare_helios::core::schema::wire::ProtectedCore {
            version: flare_helios::core::schema::FORMAT_VERSION,
            core_id: vec![7u8; 32],
            core_body: vec![1, 2, 3, 4],
            core_signature: vec![0u8; 64],
            signer: vec![1u8; 32],
            deployments: vec![],
            ranks: vec![],
        };
        let manifest_bytes = prost::Message::encode_to_vec(&manifest_env);
        let loc_bytes = prost::Message::encode_to_vec(
            &flare_helios::core::schema::wire::LocationSet {
                version: flare_helios::core::schema::FORMAT_VERSION,
                ..Default::default()
            },
        );
        let mut out = Vec::new();
        let mut writer = container::Writer::new(&mut out, container::PAYLOAD_FORMAT).unwrap();
        // Push manifest past the 64 KiB initial window so fetch_spans exercises Range requests.
        writer
            .add("pad.front", 72 << 10, container::Source::Zero(72 << 10))
            .unwrap();
        writer
            .add(
                reader::MANIFEST,
                manifest_bytes.len() as u64,
                container::Source::Bytes(manifest_bytes),
            )
            .unwrap();
        if gap_between_metadata > 0 {
            writer
                .add(
                    "pad.middle",
                    gap_between_metadata,
                    container::Source::Zero(gap_between_metadata),
                )
                .unwrap();
        }
        writer
            .add(
                reader::LOCATIONS,
                loc_bytes.len() as u64,
                container::Source::Bytes(loc_bytes),
            )
            .unwrap();
        writer.finish().unwrap();
        out
    }

    #[test]
    fn short_206_partial_content_responses_reassemble_without_panicking() {
        let commit = "0123456789abcdef0123456789abcdef01234567";
        let container_bytes = minimal_payload_container_with_layout(4096);
        // Server caps every 206 Partial Content response at 4096 bytes, forcing multi-chunk
        // reassembly across the 64 KiB initial read and subsequent span reads.
        let server = start_range_server(
            "org/short-206",
            "gb202",
            commit,
            "sub/model.safetensors",
            container_bytes,
            Some(4096),
            false,
        );
        let fetched = fetch_remote_metadata_at(
            &server.endpoint,
            "org/short-206",
            "gb202",
            1,
            None,
            None,
        )
        .unwrap();
        assert_eq!(fetched.filename, "sub/model.safetensors");
        assert!(
            server.range_hits.load(Ordering::Relaxed) >= 16,
            "expected multi-chunk 206 continuation"
        );
    }

    #[test]
    fn short_206_chunk_cap_fails_closed_against_hostile_server() {
        let commit = "0123456789abcdef0123456789abcdef01234567";
        let container_bytes = minimal_payload_container_with_layout(0);
        // Server drips 1 byte per 206 response; client must stop at MAX_SHORT_RANGE_CHUNKS.
        let server = start_range_server(
            "org/hostile-206",
            "gb202",
            commit,
            "model.safetensors",
            container_bytes,
            Some(1),
            false,
        );
        let err = fetch_remote_metadata_at(
            &server.endpoint,
            "org/hostile-206",
            "gb202",
            1,
            None,
            None,
        )
        .err()
        .expect("hostile 1-byte short 206 stream must fail closed")
        .to_string();
        assert!(err.contains("too many short HTTP 206"), "{err}");
        assert_eq!(
            server.range_hits.load(Ordering::Relaxed),
            MAX_SHORT_RANGE_CHUNKS
        );
    }

    #[test]
    fn content_range_rejects_last_greater_or_equal_to_total() {
        let commit = "0123456789abcdef0123456789abcdef01234567";
        let container_bytes = minimal_payload_container_with_layout(0);
        let server = start_range_server(
            "org/bad-total",
            "gb202",
            commit,
            "model.safetensors",
            container_bytes,
            None,
            true,
        );
        let err = fetch_remote_metadata_at(
            &server.endpoint,
            "org/bad-total",
            "gb202",
            1,
            None,
            None,
        )
        .err()
        .expect("Content-Range with last >= total must fail closed")
        .to_string();
        assert!(err.contains("incompatible"), "{err}");
    }

    #[test]
    fn range_span_coalescing_merges_nearby_spans_and_splits_distant_spans() {
        let commit = "0123456789abcdef0123456789abcdef01234567";
        // Gap <= COALESCE_GAP_BYTES (8 KiB): initial 64 KiB request + 1 coalesced span request = 2 hits.
        let close_bytes = minimal_payload_container_with_layout(8 << 10);
        let close_server = start_range_server(
            "org/coalesce-close",
            "gb202",
            commit,
            "model.safetensors",
            close_bytes,
            None,
            false,
        );
        fetch_remote_metadata_at(
            &close_server.endpoint,
            "org/coalesce-close",
            "gb202",
            1,
            None,
            None,
        )
        .unwrap();
        assert_eq!(
            close_server.range_hits.load(Ordering::Relaxed),
            2,
            "nearby metadata spans must coalesce into a single Range request"
        );

        // Gap > COALESCE_GAP_BYTES (64 KiB): initial 64 KiB request + 2 separate span requests = 3 hits.
        let far_bytes = minimal_payload_container_with_layout(64 << 10);
        let far_server = start_range_server(
            "org/coalesce-far",
            "gb202",
            commit,
            "model.safetensors",
            far_bytes,
            None,
            false,
        );
        fetch_remote_metadata_at(
            &far_server.endpoint,
            "org/coalesce-far",
            "gb202",
            1,
            None,
            None,
        )
        .unwrap();
        assert_eq!(
            far_server.range_hits.load(Ordering::Relaxed),
            3,
            "distant metadata spans must stay in separate Range requests"
        );
    }

    #[test]
    fn legacy_unaligned_header_reports_payload_format_only_error() {
        let commit = "0123456789abcdef0123456789abcdef01234567";
        let header = br#"{"__metadata__":{"format":"flare"},"flare.payload":{"dtype":"U8","shape":[4],"data_offsets":[0,4]}}"#;
        let mut legacy = (header.len() as u64).to_le_bytes().to_vec();
        legacy.extend_from_slice(header);
        legacy.extend_from_slice(&[0u8; 4]);
        let server = start_range_server(
            "org/legacy-core",
            "gb202",
            commit,
            "model.safetensors",
            legacy,
            None,
            false,
        );
        let err = fetch_remote_metadata_at(
            &server.endpoint,
            "org/legacy-core",
            "gb202",
            1,
            None,
            None,
        )
        .err()
        .expect("legacy format core must fail closed")
        .to_string();
        assert!(err.contains("payload-format cores only"), "{err}");
    }

    #[test]
    fn legacy_unaligned_header_without_known_size_reports_payload_format_only_error() {
        let commit = "0123456789abcdef0123456789abcdef01234567";
        let header = br#"{"__metadata__":{"format":"flare"},"flare.payload":{"dtype":"U8","shape":[4],"data_offsets":[0,4]}}"#;
        let mut legacy = (header.len() as u64).to_le_bytes().to_vec();
        legacy.extend_from_slice(header);
        legacy.extend_from_slice(&[0u8; 4]);

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let endpoint = format!("http://{addr}");
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop);
        let bytes_bg = Arc::new(legacy);
        let handle = std::thread::spawn(move || {
            for stream in listener.incoming() {
                if stop_bg.load(Ordering::Relaxed) {
                    break;
                }
                let Ok(mut stream) = stream else { break };
                let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut request_line = String::new();
                if reader.read_line(&mut request_line).unwrap_or(0) == 0 {
                    continue;
                }
                let path = request_line
                    .split_whitespace()
                    .nth(1)
                    .unwrap_or("")
                    .to_owned();
                let mut range_hdr: Option<String> = None;
                loop {
                    let mut line = String::new();
                    if reader.read_line(&mut line).unwrap_or(0) == 0
                        || line == "\r\n"
                        || line == "\n"
                    {
                        break;
                    }
                    if let Some((k, v)) = line.split_once(':')
                        && k.eq_ignore_ascii_case("range")
                    {
                        range_hdr = Some(v.trim().to_owned());
                    }
                }
                if path == "/api/models/org/legacy-nosize/revision/gb202?blobs=true" {
                    // Omit size and lfs so known_primary_size is None (initial range is 0..=7).
                    let body = serde_json::json!({
                        "sha": commit,
                        "siblings": [{ "rfilename": "model.safetensors" }]
                    })
                    .to_string();
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        body.len(),
                        body
                    );
                    let _ = stream.write_all(resp.as_bytes());
                } else if path == format!("/org/legacy-nosize/resolve/{commit}/model.safetensors")
                {
                    let total = bytes_bg.len() as u64;
                    let range = range_hdr.as_deref().unwrap().strip_prefix("bytes=").unwrap();
                    let (s, e) = range.split_once('-').unwrap();
                    let start: u64 = s.parse().unwrap();
                    let end: u64 = e.parse::<u64>().unwrap().min(total - 1);
                    let slice = &bytes_bg[start as usize..=end as usize];
                    let header = format!(
                        "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {start}-{end}/{total}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        slice.len()
                    );
                    let _ = stream.write_all(header.as_bytes());
                    let _ = stream.write_all(slice);
                }
            }
        });

        let err = fetch_remote_metadata_at(
            &endpoint,
            "org/legacy-nosize",
            "gb202",
            1,
            None,
            None,
        )
        .err()
        .expect("legacy core without sibling size must report payload-format only")
        .to_string();
        assert!(err.contains("payload-format cores only"), "{err}");

        stop.store(true, Ordering::Relaxed);
        let _ = std::net::TcpStream::connect(addr);
        let _ = handle.join();
    }

    #[test]
    fn fetch_remote_metadata_at_rejects_invalid_repo_id() {
        for bad in ["org/repo@rev", "../escape", "no-slash", "a/b/c", ""] {
            let err = fetch_remote_metadata_at(
                "http://127.0.0.1:1",
                bad,
                "gb202",
                1,
                None,
                None,
            )
            .err()
            .expect("invalid repo_id must be rejected before network I/O")
            .to_string();
            assert!(err.contains("ORG/NAME"), "unexpected error for {bad:?}: {err}");
        }
    }

    #[test]
    fn expired_presigned_cdn_redirect_evicts_and_refreshes_once() {
        let commit = "0123456789abcdef0123456789abcdef01234567";
        let primary_bytes = Arc::new(minimal_payload_container_with_layout(64 << 10));

        let run_case = |expired_status: u16, fail_second_cdn: bool| {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = listener.local_addr().unwrap();
            let endpoint = format!("http://{addr}");
            let stop = Arc::new(AtomicBool::new(false));
            let stop_bg = Arc::clone(&stop);
            let bytes_bg = Arc::clone(&primary_bytes);
            let origin_redirects = Arc::new(AtomicUsize::new(0));
            let origin_redirects_bg = Arc::clone(&origin_redirects);
            let cdn1_hits = Arc::new(AtomicUsize::new(0));
            let cdn1_hits_bg = Arc::clone(&cdn1_hits);
            let cdn2_hits = Arc::new(AtomicUsize::new(0));
            let cdn2_hits_bg = Arc::clone(&cdn2_hits);

            let handle = std::thread::spawn(move || {
                for stream in listener.incoming() {
                    if stop_bg.load(Ordering::Relaxed) {
                        break;
                    }
                    let Ok(mut stream) = stream else { break };
                    let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
                    let mut reader = BufReader::new(stream.try_clone().unwrap());
                    let mut request_line = String::new();
                    if reader.read_line(&mut request_line).unwrap_or(0) == 0 {
                        continue;
                    }
                    let path = request_line
                        .split_whitespace()
                        .nth(1)
                        .unwrap_or("")
                        .to_owned();
                    let mut range_hdr: Option<String> = None;
                    loop {
                        let mut line = String::new();
                        if reader.read_line(&mut line).unwrap_or(0) == 0
                            || line == "\r\n"
                            || line == "\n"
                        {
                            break;
                        }
                        if let Some((k, v)) = line.split_once(':')
                            && k.eq_ignore_ascii_case("range")
                        {
                            range_hdr = Some(v.trim().to_owned());
                        }
                    }

                    let api_path = "/api/models/org/cdn-refresh/revision/gb202?blobs=true";
                    let resolve_path =
                        format!("/org/cdn-refresh/resolve/{commit}/model.safetensors");
                    if path == api_path {
                        let body = serde_json::json!({
                            "sha": commit,
                            "siblings": [{
                                "rfilename": "model.safetensors",
                                "size": bytes_bg.len() as u64,
                            }]
                        })
                        .to_string();
                        let resp = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                            body.len(),
                            body
                        );
                        let _ = stream.write_all(resp.as_bytes());
                    } else if path == resolve_path {
                        let n = origin_redirects_bg.fetch_add(1, Ordering::Relaxed);
                        let target = if n == 0 { "/cdn/v1" } else { "/cdn/v2" };
                        let resp = format!(
                            "HTTP/1.1 302 Found\r\nLocation: {target}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                        );
                        let _ = stream.write_all(resp.as_bytes());
                    } else if path == "/cdn/v1" {
                        let hit = cdn1_hits_bg.fetch_add(1, Ordering::Relaxed);
                        if hit >= 1 {
                            let resp = format!(
                                "HTTP/1.1 {expired_status} Expired\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                            );
                            let _ = stream.write_all(resp.as_bytes());
                            continue;
                        }
                        let total = bytes_bg.len() as u64;
                        let range = range_hdr.as_deref().unwrap().strip_prefix("bytes=").unwrap();
                        let (s, e) = range.split_once('-').unwrap();
                        let start: u64 = s.parse().unwrap();
                        let end: u64 = e.parse::<u64>().unwrap().min(total - 1);
                        let slice = &bytes_bg[start as usize..=end as usize];
                        let header = format!(
                            "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {start}-{end}/{total}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            slice.len()
                        );
                        let _ = stream.write_all(header.as_bytes());
                        let _ = stream.write_all(slice);
                    } else if path == "/cdn/v2" {
                        cdn2_hits_bg.fetch_add(1, Ordering::Relaxed);
                        if fail_second_cdn {
                            let resp = format!(
                                "HTTP/1.1 {expired_status} Still Denied\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                            );
                            let _ = stream.write_all(resp.as_bytes());
                            continue;
                        }
                        let total = bytes_bg.len() as u64;
                        let range = range_hdr.as_deref().unwrap().strip_prefix("bytes=").unwrap();
                        let (s, e) = range.split_once('-').unwrap();
                        let start: u64 = s.parse().unwrap();
                        let end: u64 = e.parse::<u64>().unwrap().min(total - 1);
                        let slice = &bytes_bg[start as usize..=end as usize];
                        let header = format!(
                            "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {start}-{end}/{total}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            slice.len()
                        );
                        let _ = stream.write_all(header.as_bytes());
                        let _ = stream.write_all(slice);
                    }
                }
            });

            let result = fetch_remote_metadata_at(
                &endpoint,
                "org/cdn-refresh",
                "gb202",
                1,
                None,
                None,
            );
            stop.store(true, Ordering::Relaxed);
            let _ = std::net::TcpStream::connect(addr);
            let _ = handle.join();
            (
                result,
                origin_redirects.load(Ordering::Relaxed),
                cdn1_hits.load(Ordering::Relaxed),
                cdn2_hits.load(Ordering::Relaxed),
            )
        };

        for status in [403, 410] {
            let (res, redirects, v1_hits, v2_hits) = run_case(status, false);
            assert!(res.is_ok(), "status {status} should refresh once and succeed");
            assert_eq!(redirects, 2, "expected initial redirect + one refresh");
            assert_eq!(v1_hits, 2, "expected 1 success + 1 expired hit on v1");
            assert_eq!(v2_hits, 2, "expected refreshed v2 to serve remaining spans");
        }

        // If the refreshed CDN URL also returns 403, fail closed without looping.
        let (res, redirects, _v1_hits, v2_hits) = run_case(403, true);
        let err = res.err().expect("double 403 must fail closed").to_string();
        assert!(err.contains("HTTP 403"), "{err}");
        assert_eq!(redirects, 2);
        assert_eq!(v2_hits, 1);
    }

    #[test]
    fn revision_json_follows_same_origin_redirect_and_rejects_cross_origin_redirect() {
        let commit = "0123456789abcdef0123456789abcdef01234567";
        let primary_bytes = Arc::new(minimal_payload_container_with_layout(0));

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let endpoint = format!("http://{addr}");
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop);
        let bytes_bg = Arc::clone(&primary_bytes);
        let handle = std::thread::spawn(move || {
            for stream in listener.incoming() {
                if stop_bg.load(Ordering::Relaxed) {
                    break;
                }
                let Ok(mut stream) = stream else { break };
                let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut request_line = String::new();
                if reader.read_line(&mut request_line).unwrap_or(0) == 0 {
                    continue;
                }
                let path = request_line
                    .split_whitespace()
                    .nth(1)
                    .unwrap_or("")
                    .to_owned();
                let mut range_hdr: Option<String> = None;
                loop {
                    let mut line = String::new();
                    if reader.read_line(&mut line).unwrap_or(0) == 0
                        || line == "\r\n"
                        || line == "\n"
                    {
                        break;
                    }
                    if let Some((k, v)) = line.split_once(':')
                        && k.eq_ignore_ascii_case("range")
                    {
                        range_hdr = Some(v.trim().to_owned());
                    }
                }
                if path == "/api/models/org/old-name/revision/gb202?blobs=true" {
                    let resp = "HTTP/1.1 307 Temporary Redirect\r\nLocation: /api/models/org/new-name/revision/gb202?blobs=true\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
                    let _ = stream.write_all(resp.as_bytes());
                } else if path == "/api/models/org/new-name/revision/gb202?blobs=true" {
                    let body = serde_json::json!({
                        "sha": commit,
                        "siblings": [{ "rfilename": "model.safetensors", "size": bytes_bg.len() as u64 }]
                    })
                    .to_string();
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        body.len(),
                        body
                    );
                    let _ = stream.write_all(resp.as_bytes());
                } else if path == "/api/models/org/cross-origin/revision/gb202?blobs=true" {
                    let resp = "HTTP/1.1 307 Temporary Redirect\r\nLocation: https://evil.example/api\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
                    let _ = stream.write_all(resp.as_bytes());
                } else if path == format!("/org/old-name/resolve/{commit}/model.safetensors") {
                    let total = bytes_bg.len() as u64;
                    let range = range_hdr.as_deref().unwrap().strip_prefix("bytes=").unwrap();
                    let (s, e) = range.split_once('-').unwrap();
                    let start: u64 = s.parse().unwrap();
                    let end: u64 = e.parse::<u64>().unwrap().min(total - 1);
                    let slice = &bytes_bg[start as usize..=end as usize];
                    let header = format!(
                        "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {start}-{end}/{total}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        slice.len()
                    );
                    let _ = stream.write_all(header.as_bytes());
                    let _ = stream.write_all(slice);
                }
            }
        });

        let ok = fetch_remote_metadata_at(
            &endpoint,
            "org/old-name",
            "gb202",
            1,
            None,
            None,
        )
        .unwrap();
        assert_eq!(ok.commit, commit);

        let err = fetch_remote_metadata_at(
            &endpoint,
            "org/cross-origin",
            "gb202",
            1,
            None,
            None,
        )
        .err()
        .expect("cross-origin Hub API redirect must fail closed")
        .to_string();
        assert!(err.contains("different origin"), "{err}");

        stop.store(true, Ordering::Relaxed);
        let _ = std::net::TcpStream::connect(addr);
        let _ = handle.join();
    }

    #[test]
    fn download_closure_resolves_subdirectory_and_external_repository_file_sizes_and_fails_closed()
    {
        use flare_helios::runtime_core::CompanionFile;

        let main_commit = "0123456789abcdef0123456789abcdef01234567";
        let ext_commit = "1111111111111111111111111111111111111111";
        let alt_commit = "2222222222222222222222222222222222222222";
        let bad_sha_commit = "3333333333333333333333333333333333333333";
        let primary_bytes = Arc::new(minimal_payload_container_with_layout(0));

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let endpoint = format!("http://{addr}");
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop);
        let bytes_bg = Arc::clone(&primary_bytes);
        let ext_api_hits = Arc::new(AtomicUsize::new(0));
        let ext_api_hits_bg = Arc::clone(&ext_api_hits);

        let handle = std::thread::spawn(move || {
            for stream in listener.incoming() {
                if stop_bg.load(Ordering::Relaxed) {
                    break;
                }
                let Ok(mut stream) = stream else { break };
                let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut request_line = String::new();
                if reader.read_line(&mut request_line).unwrap_or(0) == 0 {
                    continue;
                }
                let path = request_line
                    .split_whitespace()
                    .nth(1)
                    .unwrap_or("")
                    .to_owned();
                let mut range_hdr: Option<String> = None;
                loop {
                    let mut line = String::new();
                    if reader.read_line(&mut line).unwrap_or(0) == 0
                        || line == "\r\n"
                        || line == "\n"
                    {
                        break;
                    }
                    if let Some((k, v)) = line.split_once(':')
                        && k.eq_ignore_ascii_case("range")
                    {
                        range_hdr = Some(v.trim().to_owned());
                    }
                }

                let json_reply = |s: &mut std::net::TcpStream, body: serde_json::Value| {
                    let text = body.to_string();
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        text.len(),
                        text
                    );
                    let _ = s.write_all(resp.as_bytes());
                };

                if path == "/api/models/org/main-core/revision/gb202?blobs=true" {
                    json_reply(
                        &mut stream,
                        serde_json::json!({
                            "sha": main_commit,
                            "siblings": [
                                { "rfilename": "sub/model.safetensors", "size": bytes_bg.len() as u64 },
                                { "rfilename": "sub/graphs/g0.safetensors", "lfs": { "size": 50_000u64 } },
                            ]
                        }),
                    );
                } else if path
                    == format!("/api/models/org/ext-weights/revision/{ext_commit}?blobs=true")
                {
                    ext_api_hits_bg.fetch_add(1, Ordering::Relaxed);
                    json_reply(
                        &mut stream,
                        serde_json::json!({
                            "sha": ext_commit,
                            "siblings": [
                                // Full companion file size including framing and sibling tensors.
                                { "rfilename": "weights/shared.safetensors", "lfs": { "size": 123_456_789u64 } },
                            ]
                        }),
                    );
                } else if path
                    == format!("/api/models/org/main-core/revision/{alt_commit}?blobs=true")
                {
                    json_reply(
                        &mut stream,
                        serde_json::json!({
                            "sha": alt_commit,
                            "siblings": [
                                { "rfilename": "weights/alt.safetensors", "size": 98_765u64 },
                            ]
                        }),
                    );
                } else if path
                    == format!("/api/models/org/bad-sha/revision/{bad_sha_commit}?blobs=true")
                {
                    json_reply(
                        &mut stream,
                        serde_json::json!({
                            "sha": ext_commit,
                            "siblings": [
                                { "rfilename": "weights/x.safetensors", "size": 1024u64 },
                            ]
                        }),
                    );
                } else if path
                    == format!("/org/main-core/resolve/{main_commit}/sub/model.safetensors")
                {
                    let total = bytes_bg.len() as u64;
                    let range = range_hdr.as_deref().unwrap().strip_prefix("bytes=").unwrap();
                    let (s, e) = range.split_once('-').unwrap();
                    let start: u64 = s.parse().unwrap();
                    let end: u64 = e.parse::<u64>().unwrap().min(total - 1);
                    let slice = &bytes_bg[start as usize..=end as usize];
                    let header = format!(
                        "HTTP/1.1 206 Partial Content\r\nContent-Range: bytes {start}-{end}/{total}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        slice.len()
                    );
                    let _ = stream.write_all(header.as_bytes());
                    let _ = stream.write_all(slice);
                } else {
                    let _ = stream.write_all(
                        b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                    );
                }
            }
        });

        let fetched = fetch_remote_metadata_at(
            &endpoint,
            "org/main-core",
            "gb202",
            1,
            None,
            None,
        )
        .unwrap();

        let companions = vec![
            CompanionFile {
                relative: "graphs/g0.safetensors".into(),
                external_repository: None,
            },
            CompanionFile {
                relative: "weights/shared.safetensors".into(),
                external_repository: Some(("org/ext-weights".into(), ext_commit.into())),
            },
            // Duplicate external reference must be deduplicated and hit the revision API once.
            CompanionFile {
                relative: "weights/shared.safetensors".into(),
                external_repository: Some(("org/ext-weights".into(), ext_commit.into())),
            },
            // Empty repository names the primary repository at an alternate commit.
            CompanionFile {
                relative: "weights/alt.safetensors".into(),
                external_repository: Some((String::new(), alt_commit.into())),
            },
        ];
        let (total_bytes, total_files) = fetched.download_closure(&companions).unwrap();
        assert_eq!(
            total_bytes,
            fetched.primary_size + 50_000 + 123_456_789 + 98_765
        );
        assert_eq!(total_files, 4);
        assert_eq!(ext_api_hits.load(Ordering::Relaxed), 1);

        // Missing same-repo companion fails closed.
        let err = fetched
            .download_closure(&[CompanionFile {
                relative: "graphs/missing.safetensors".into(),
                external_repository: None,
            }])
            .err()
            .expect("missing same-repo companion must fail closed")
            .to_string();
        assert!(err.contains("missing companion file"), "{err}");

        // Missing external companion fails closed.
        let err = fetched
            .download_closure(&[CompanionFile {
                relative: "weights/absent.safetensors".into(),
                external_repository: Some(("org/ext-weights".into(), ext_commit.into())),
            }])
            .err()
            .expect("missing external companion must fail closed")
            .to_string();
        assert!(err.contains("missing companion file"), "{err}");

        // Missing external repository (404) fails closed.
        let err = fetched
            .download_closure(&[CompanionFile {
                relative: "weights/x.safetensors".into(),
                external_repository: Some(("org/does-not-exist".into(), ext_commit.into())),
            }])
            .err()
            .expect("404 external repo must fail closed")
            .to_string();
        assert!(err.contains("HTTP 404"), "{err}");

        // External revision resolving to a different commit SHA fails closed.
        let err = fetched
            .download_closure(&[CompanionFile {
                relative: "weights/x.safetensors".into(),
                external_repository: Some(("org/bad-sha".into(), bad_sha_commit.into())),
            }])
            .err()
            .expect("external commit mismatch must fail closed")
            .to_string();
        assert!(err.contains("unexpected commit"), "{err}");

        stop.store(true, Ordering::Relaxed);
        let _ = std::net::TcpStream::connect(addr);
        let _ = handle.join();
    }

    #[test]
    fn fetch_spans_handles_zero_length_spans_past_initial_buffer_without_range_requests() {
        let commit = "0123456789abcdef0123456789abcdef01234567";
        let payload: Vec<u8> = (0..4096u32).map(|i| (i % 251) as u8).collect();
        let server = start_range_server(
            "org/zero-span",
            "gb202",
            commit,
            "model.safetensors",
            payload.clone(),
            None,
            false,
        );
        let url = format!(
            "{}/org/zero-span/resolve/{commit}/model.safetensors",
            server.endpoint
        );
        let mut client = RangeClient::new(&server.endpoint, None);

        // Zero-length spans past `initial_len` (and at offset 0 with empty initial buffer)
        // must succeed without issuing any Range request or underflowing `fetch_end - 1`.
        let empty_only = fetch_spans(
            &mut client,
            &url,
            &[],
            0,
            &[
                container::TensorSpan { offset: 0, len: 0 },
                container::TensorSpan {
                    offset: 1024,
                    len: 0,
                },
            ],
        )
        .unwrap();
        assert_eq!(empty_only, vec![Vec::<u8>::new(), Vec::<u8>::new()]);
        assert_eq!(server.range_hits.load(Ordering::Relaxed), 0);
        assert_eq!(client.bytes_received, 0);

        // Mixed batch: zero-length span past `initial_len` alongside a non-empty span.
        let mixed = fetch_spans(
            &mut client,
            &url,
            &payload[..64],
            128,
            &[
                container::TensorSpan {
                    offset: 500,
                    len: 0,
                },
                container::TensorSpan {
                    offset: 600,
                    len: 32,
                },
            ],
        )
        .unwrap();
        assert!(mixed[0].is_empty());
        assert_eq!(mixed[1], payload[728..760]);
        assert_eq!(server.range_hits.load(Ordering::Relaxed), 1);
        assert_eq!(client.bytes_received, 32);
    }

    #[test]
    fn checked_range_length_rejects_u64_max_wraparound_without_network_io() {
        assert_eq!(
            checked_inclusive_range_len(0, MAX_TOTAL_METADATA_BYTES - 1).unwrap(),
            MAX_TOTAL_METADATA_BYTES
        );
        let over_err = checked_inclusive_range_len(0, MAX_TOTAL_METADATA_BYTES)
            .err()
            .expect("length MAX_TOTAL_METADATA_BYTES + 1 must fail")
            .to_string();
        assert!(over_err.contains("exceeds metadata safety limit"), "{over_err}");

        let mut client = RangeClient::new("http://127.0.0.1:1", None);
        for (start, end, expected_substr) in [
            (0, u64::MAX, "exceeds metadata safety limit"),
            (10, 5, "invalid HTTP Range bounds"),
            (0, MAX_TOTAL_METADATA_BYTES, "exceeds metadata safety limit"),
        ] {
            let err_exact = client
                .get_range_exact("http://127.0.0.1:1/never", start, end)
                .err()
                .expect("invalid/overflowing get_range_exact must fail")
                .to_string();
            assert!(
                err_exact.contains(expected_substr),
                "get_range_exact({start}, {end}): {err_exact}"
            );
            let err_once = client
                .get_range_once("http://127.0.0.1:1/never", start, end)
                .err()
                .expect("invalid/overflowing get_range_once must fail")
                .to_string();
            assert!(
                err_once.contains(expected_substr),
                "get_range_once({start}, {end}): {err_once}"
            );
        }
        assert_eq!(client.bytes_received, 0);
    }

    #[test]
    fn cumulative_metadata_transfer_cap_rejects_multi_group_and_gap_padding_overflow() {
        let commit = "0123456789abcdef0123456789abcdef01234567";
        let payload: Vec<u8> = (0..65536u32).map(|i| (i % 251) as u8).collect();
        let server = start_range_server(
            "org/cap-check",
            "gb202",
            commit,
            "model.safetensors",
            payload.clone(),
            Some(64),
            false,
        );
        let url = format!(
            "{}/org/cap-check/resolve/{commit}/model.safetensors",
            server.endpoint
        );

        // Case 1: Two distant groups (gap > COALESCE_GAP_BYTES) of 200 bytes each; each group
        // fits inside the 256-byte cap alone, but their cumulative transfer (400 > 256) fails
        // closed before the second group hits the network.
        let mut client = RangeClient::new(&server.endpoint, None).with_max_total_bytes(256);
        let err = fetch_spans(
            &mut client,
            &url,
            &[],
            0,
            &[
                container::TensorSpan {
                    offset: 128,
                    len: 200,
                },
                container::TensorSpan {
                    offset: 32768,
                    len: 200,
                },
            ],
        )
        .err()
        .expect("cumulative multi-group transfer exceeding cap must fail closed")
        .to_string();
        assert!(
            err.contains("cumulative HTTP Range metadata transfer exceeds safety limit"),
            "{err}"
        );
        assert_eq!(client.bytes_received, 200);
        let hits_after_group1 = server.range_hits.load(Ordering::Relaxed);
        assert!(hits_after_group1 >= 4, "first 200-byte group ran with 64-byte chunks");

        // Case 2: Coalesced gap padding (two 16-byte spans separated by 1024 bytes <=
        // COALESCE_GAP_BYTES -> 1056-byte range > 512-byte cap) fails closed before any I/O.
        let mut gap_client = RangeClient::new(&server.endpoint, None).with_max_total_bytes(512);
        let err = fetch_spans(
            &mut gap_client,
            &url,
            &[],
            0,
            &[
                container::TensorSpan {
                    offset: 128,
                    len: 16,
                },
                container::TensorSpan {
                    offset: 128 + 16 + 1024,
                    len: 16,
                },
            ],
        )
        .err()
        .expect("coalesced gap padding exceeding cumulative cap must fail closed")
        .to_string();
        assert!(
            err.contains("cumulative HTTP Range metadata transfer exceeds safety limit"),
            "{err}"
        );
        assert_eq!(gap_client.bytes_received, 0);
        assert_eq!(
            server.range_hits.load(Ordering::Relaxed),
            hits_after_group1,
            "rejected coalesced request must not perform network I/O"
        );

        // Case 3: Short 206 continuation that exactly fills the cumulative budget succeeds,
        // and any subsequent 1-byte request fails closed before network I/O.
        let mut exact_client = RangeClient::new(&server.endpoint, None).with_max_total_bytes(128);
        let (bytes, _) = exact_client.get_range_exact(&url, 0, 127).unwrap();
        assert_eq!(bytes, payload[..128]);
        assert_eq!(exact_client.bytes_received, 128);
        let hits_before_extra = server.range_hits.load(Ordering::Relaxed);
        let err = exact_client
            .get_range_exact(&url, 128, 128)
            .err()
            .expect("1 byte past cumulative budget must fail closed")
            .to_string();
        assert!(
            err.contains("cumulative HTTP Range metadata transfer exceeds safety limit"),
            "{err}"
        );
        assert_eq!(server.range_hits.load(Ordering::Relaxed), hits_before_extra);
    }
}
