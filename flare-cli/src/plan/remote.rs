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

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

const DEFAULT_HF_ENDPOINT: &str = "https://huggingface.co";
const API_RESPONSE_LIMIT: u64 = 16 << 20;
const INITIAL_RANGE_BYTES: u64 = 64 << 10;
const COALESCE_GAP_BYTES: u64 = 16 << 10;
const MAX_REDIRECTS: usize = 6;
const HTTP_TIMEOUT: Duration = Duration::from_secs(30);
const MAX_TOTAL_METADATA_BYTES: u64 = (schema::MAX_ENVELOPE as u64) + (schema::MAX_BODY as u64);

/// Authenticated-ready metadata slices fetched via HTTP Range without downloading bulk weights.
pub(super) struct RemoteCore {
    pub repository: String,
    pub revision: String,
    pub commit: String,
    pub filename: String,
    pub primary_size: u64,
    pub sibling_sizes: BTreeMap<String, u64>,
    pub manifest: Vec<u8>,
    pub locations: Vec<u8>,
    pub external_bodies: Vec<([u8; 32], Vec<u8>)>,
    pub metadata_bytes_transferred: u64,
    #[cfg_attr(not(test), allow(dead_code))]
    pub range_requests: usize,
}

impl RemoteCore {
    pub fn body_store(&self) -> Option<Arc<dyn BodyStore>> {
        if self.external_bodies.is_empty() {
            None
        } else {
            Some(Arc::new(MemoryBodyStore::from_entries(
                self.external_bodies.clone(),
            )))
        }
    }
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

#[derive(Clone, Copy, Debug)]
struct TensorRange {
    offset: u64,
    len: u64,
}

struct ParsedHeader {
    data_start: u64,
    tensors: BTreeMap<String, TensorRange>,
}

/// Resolve a Hugging Face repository reference and fetch only primary metadata tensors via HTTP Range.
pub(super) fn fetch(source: &str, args: &crate::cli::Run) -> Result<RemoteCore> {
    let (repo_id, given_revision) = crate::hub::repository(source)?;
    let (revision, fallback_max_tp) = resolve_revision_target(given_revision, args)?;
    let token = flare::hub::token(&(&args.hub).into())?;
    fetch_at(
        DEFAULT_HF_ENDPOINT,
        repo_id,
        &revision,
        fallback_max_tp,
        args.hub.filename.as_deref(),
        token.as_deref(),
    )
}

fn resolve_revision_target(
    given_revision: Option<&str>,
    args: &crate::cli::Run,
) -> Result<(String, usize)> {
    let explicit = args.hub.revision.as_deref().or(given_revision);
    let mut auto_gpu_count = None;
    let revision = match explicit {
        Some(rev) => {
            if args.gpus.is_empty()
                && args.hub.tensor_parallel.is_empty()
                && flare_helios::core::naming::PLATFORMS.contains(&rev)
                && let Ok(plan) = crate::hardware::detect_hub_plan_isolated(Some(rev))
                && plan.compatible_gpu_count > 0
            {
                auto_gpu_count = Some(plan.compatible_gpu_count);
            }
            rev.to_owned()
        }
        None => {
            if args.gpus.is_empty() {
                let plan = crate::hardware::detect_hub_plan_isolated(None)?;
                if args.hub.tensor_parallel.is_empty() && plan.compatible_gpu_count > 0 {
                    auto_gpu_count = Some(plan.compatible_gpu_count);
                }
                plan.platform
            } else {
                crate::hardware::detect_isolated(args.gpus.len())?
            }
        }
    };
    let fallback_max_tp = args
        .hub
        .tensor_parallel
        .iter()
        .copied()
        .max()
        .map(|n| n as usize)
        .unwrap_or_else(|| args.gpus.len().max(auto_gpu_count.unwrap_or(0)))
        .max(1);
    Ok((revision, fallback_max_tp))
}

pub(super) fn fetch_at(
    endpoint: &str,
    repo_id: &str,
    revision: &str,
    fallback_max_tp: usize,
    requested_filename: Option<&str>,
    token: Option<&str>,
) -> Result<RemoteCore> {
    validate_relative(revision)?;
    let endpoint = endpoint.trim_end_matches('/');
    let mut client = RangeClient::new(endpoint, token);

    let (resolved_revision, info) =
        client.fetch_revision_info(repo_id, revision, fallback_max_tp)?;
    validate_commit(&info.sha)?;

    let mut sibling_sizes = BTreeMap::new();
    for sibling in &info.siblings {
        if let Some(size) = sibling.lfs.as_ref().map(|lfs| lfs.size).or(sibling.size) {
            sibling_sizes.insert(sibling.rfilename.clone(), size);
        }
    }
    let filename = choose_file(
        info.siblings.into_iter().map(|s| s.rfilename),
        requested_filename,
    )?;
    let known_primary_size = sibling_sizes.get(&filename).copied();
    let resolve_url = format!(
        "{endpoint}/{repo_id}/resolve/{}/{}",
        info.sha,
        encode_path(&filename)
    );

    // Fetch prefix + header in one bounded Range request when possible.
    let initial_end = match known_primary_size {
        Some(0) => return Err(format!("remote core {filename} is empty").into()),
        Some(size) => size.min(INITIAL_RANGE_BYTES) - 1,
        None => 7,
    };
    let (mut initial_buf, reported_total) = client.get_range(&resolve_url, 0, initial_end)?;
    let primary_size = reported_total
        .or(known_primary_size)
        .ok_or("remote server omitted total file size in Content-Range")?;
    if initial_buf.len() < 8 {
        return Err("remote core file is shorter than an 8-byte safetensors prefix".into());
    }
    let header_len = u64::from_le_bytes(initial_buf[0..8].try_into().unwrap());
    if header_len == 0
        || header_len > container::MAX_HEADER
        || header_len % container::ALIGNMENT != container::ALIGNMENT - 8
    {
        return Err("invalid remote core header length".into());
    }
    let data_start = header_len
        .checked_add(8)
        .ok_or("remote core header length overflow")?;
    if data_start > primary_size {
        return Err("remote core header exceeds file size".into());
    }
    if (initial_buf.len() as u64) < data_start {
        let missing_start = initial_buf.len() as u64;
        let (rest, _) = client.get_range(&resolve_url, missing_start, data_start - 1)?;
        initial_buf.extend_from_slice(&rest);
    }
    let header_bytes = &initial_buf[8..data_start as usize];
    let parsed = parse_safetensors_header(header_bytes, data_start, primary_size)?;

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
    let mut needed_external: BTreeMap<[u8; 32], u64> = BTreeMap::new();
    for dep in &envelope.deployments {
        if let Some(ext) = dep.external_body.as_ref() {
            record_external_body(&mut needed_external, ext)?;
        }
    }
    for rank in &envelope.ranks {
        if let Some(ext) = rank.external_body.as_ref() {
            record_external_body(&mut needed_external, ext)?;
        }
    }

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

    Ok(RemoteCore {
        repository: repo_id.to_owned(),
        revision: resolved_revision,
        commit: info.sha,
        filename,
        primary_size,
        sibling_sizes,
        manifest,
        locations,
        external_bodies,
        metadata_bytes_transferred: client.bytes_received,
        range_requests: client.range_requests,
    })
}

fn record_external_body(
    needed: &mut BTreeMap<[u8; 32], u64>,
    ext: &flare_helios::core::schema::wire::ExternalBody,
) -> Result<()> {
    let digest: [u8; 32] = ext
        .sha256
        .as_slice()
        .try_into()
        .map_err(|_| "malformed external metadata body digest")?;
    if ext.stored_nbytes == 0 || ext.stored_nbytes > schema::MAX_BODY as u64 {
        return Err("remote external metadata body length exceeds its limit".into());
    }
    if let Some(&prev) = needed.get(&digest)
        && prev != ext.stored_nbytes
    {
        return Err("conflicting external metadata body lengths for the same digest".into());
    }
    needed.insert(digest, ext.stored_nbytes);
    Ok(())
}

/// Fetch `spans` (in container data-relative coordinates), reusing `initial_buf` and coalescing
/// nearby ranges separated by at most `COALESCE_GAP_BYTES`.
fn fetch_spans(
    client: &mut RangeClient<'_>,
    url: &str,
    initial_buf: &[u8],
    data_start: u64,
    spans: &[TensorRange],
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
        if end <= initial_len {
            results[idx] = Some(initial_buf[start as usize..end as usize].to_vec());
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
        let (chunk, _) = client.get_range(url, fetch_start, fetch_end - 1)?;
        for (idx, start, end) in group {
            let rel_start = (start - fetch_start) as usize;
            let rel_end = (end - fetch_start) as usize;
            results[idx] = Some(chunk[rel_start..rel_end].to_vec());
        }
    }

    Ok(results.into_iter().map(Option::unwrap).collect())
}

fn parse_safetensors_header(
    header_bytes: &[u8],
    data_start: u64,
    primary_size: u64,
) -> Result<ParsedHeader> {
    if header_bytes.contains(&0) {
        return Err("remote core header contains a zero byte".into());
    }
    let root: serde_json::Map<String, serde_json::Value> = serde_json::from_slice(header_bytes)
        .map_err(|e| format!("invalid remote safetensors header: {e}"))?;
    let format = root
        .get("__metadata__")
        .and_then(|v| v.get("format"))
        .and_then(|v| v.as_str())
        .ok_or("remote safetensors header lacks __metadata__.format")?;
    if format != container::PAYLOAD_FORMAT {
        return Err(format!(
            "remote planning supports payload-format cores only (found format {format:?})"
        )
        .into());
    }
    let data_len = primary_size - data_start;
    let mut tensors = BTreeMap::new();
    for (name, value) in root {
        if name == "__metadata__" {
            continue;
        }
        let obj = value
            .as_object()
            .ok_or_else(|| format!("tensor {name:?} header entry is not an object"))?;
        let dtype = obj
            .get("dtype")
            .and_then(|v| v.as_str())
            .ok_or_else(|| format!("tensor {name:?} lacks dtype"))?;
        if dtype != "U8" {
            return Err(format!("tensor {name:?} is not U8").into());
        }
        let offsets = obj
            .get("data_offsets")
            .and_then(|v| v.as_array())
            .ok_or_else(|| format!("tensor {name:?} lacks data_offsets"))?;
        if offsets.len() != 2 {
            return Err(format!("tensor {name:?} requires two data_offsets").into());
        }
        let begin = offsets[0]
            .as_u64()
            .ok_or_else(|| format!("tensor {name:?} has invalid start offset"))?;
        let end = offsets[1]
            .as_u64()
            .ok_or_else(|| format!("tensor {name:?} has invalid end offset"))?;
        let shape = obj
            .get("shape")
            .and_then(|v| v.as_array())
            .ok_or_else(|| format!("tensor {name:?} lacks shape"))?;
        if shape.len() != 1 || shape[0].as_u64() != Some(end.saturating_sub(begin)) {
            return Err(format!("tensor {name:?} is not one-dimensional").into());
        }
        if begin > end || end > data_len {
            return Err(format!("tensor {name:?} exceeds remote container data").into());
        }
        if !name.starts_with(container::ALIGNMENT_PREFIX) && begin % container::ALIGNMENT != 0 {
            return Err(format!("tensor {name:?} is not aligned").into());
        }
        tensors.insert(
            name,
            TensorRange {
                offset: begin,
                len: end - begin,
            },
        );
    }
    Ok(ParsedHeader {
        data_start,
        tensors,
    })
}

struct RangeClient<'a> {
    agent: ureq::Agent,
    endpoint: &'a str,
    token: Option<&'a str>,
    resolved_urls: BTreeMap<String, String>,
    bytes_received: u64,
    range_requests: usize,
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
            range_requests: 0,
        }
    }

    fn fetch_revision_info(
        &mut self,
        repo_id: &str,
        revision: &str,
        fallback_max_tp: usize,
    ) -> Result<(String, RevisionResponse)> {
        match self.get_revision_json(repo_id, revision)? {
            Ok(info) => Ok((revision.to_owned(), info)),
            Err(404) if flare_helios::core::naming::PLATFORMS.contains(&revision) => {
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
        let url = format!(
            "{}/api/models/{repo_id}/revision/{}?blobs=true",
            self.endpoint,
            encode_segment(revision)
        );
        let mut req = self
            .agent
            .get(&url)
            .header("User-Agent", "flare")
            .header("Accept", "application/json");
        if let Some(token) = self.token {
            req = req.header("Authorization", &format!("Bearer {token}"));
        }
        let mut response = req
            .call()
            .map_err(|e| format!("failed to contact Hugging Face for {repo_id}@{revision}: {e}"))?;
        let status = response.status().as_u16();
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
        Ok(Ok(parsed))
    }

    fn get_range(
        &mut self,
        original_url: &str,
        start: u64,
        end: u64,
    ) -> Result<(Vec<u8>, Option<u64>)> {
        if start > end {
            return Err("invalid HTTP Range bounds".into());
        }
        let expected_max = end - start + 1;
        if expected_max > MAX_TOTAL_METADATA_BYTES {
            return Err("requested HTTP Range exceeds metadata safety limit".into());
        }
        let mut current = self
            .resolved_urls
            .get(original_url)
            .cloned()
            .unwrap_or_else(|| original_url.to_owned());
        let range_header = format!("bytes={start}-{end}");

        for _ in 0..=MAX_REDIRECTS {
            let mut req = self
                .agent
                .get(&current)
                .header("User-Agent", "flare")
                .header("Range", &range_header)
                .header("Accept-Encoding", "identity");
            if let Some(token) = self.token
                && same_origin(&current, self.endpoint)
            {
                req = req.header("Authorization", &format!("Bearer {token}"));
            }
            let mut response = req
                .call()
                .map_err(|e| format!("HTTP Range request failed for {original_url}: {e}"))?;
            self.range_requests += 1;
            let status = response.status().as_u16();

            if matches!(status, 301 | 302 | 303 | 307 | 308) {
                let location = response
                    .headers()
                    .get("location")
                    .and_then(|v| v.to_str().ok())
                    .ok_or("remote server sent a redirect without a Location header")?;
                current = resolve_redirect(&current, location)?;
                continue;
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
            let (first, last, total) = parse_content_range(&content_range)?;
            if first != start || last < first || last > end {
                return Err(format!(
                    "remote server returned Content-Range {content_range:?} incompatible with requested {range_header}"
                )
                .into());
            }
            let expected_len = last - first + 1;
            let bytes = response
                .body_mut()
                .with_config()
                .limit(expected_len + 1)
                .read_to_vec()
                .map_err(|e| format!("failed to read HTTP Range body: {e}"))?;
            if bytes.len() as u64 != expected_len {
                return Err(format!(
                    "remote server returned {} bytes for Content-Range {content_range:?} (expected {expected_len})",
                    bytes.len()
                )
                .into());
            }
            self.bytes_received = self.bytes_received.saturating_add(bytes.len() as u64);
            if current != original_url {
                self.resolved_urls.insert(original_url.to_owned(), current);
            }
            return Ok((bytes, total));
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

fn parse_content_range(header: &str) -> Result<(u64, u64, Option<u64>)> {
    let rest = header
        .trim()
        .strip_prefix("bytes ")
        .ok_or_else(|| format!("unsupported Content-Range header {header:?}"))?;
    let (span, total_str) = rest
        .split_once('/')
        .ok_or_else(|| format!("malformed Content-Range header {header:?}"))?;
    let (first_str, last_str) = span
        .split_once('-')
        .ok_or_else(|| format!("malformed Content-Range byte span {header:?}"))?;
    let first: u64 = first_str
        .parse()
        .map_err(|_| format!("invalid Content-Range start in {header:?}"))?;
    let last: u64 = last_str
        .parse()
        .map_err(|_| format!("invalid Content-Range end in {header:?}"))?;
    let total = if total_str == "*" {
        None
    } else {
        Some(
            total_str
                .parse::<u64>()
                .map_err(|_| format!("invalid Content-Range total in {header:?}"))?,
        )
    };
    Ok((first, last, total))
}

fn split_origin(url: &str) -> Option<(&str, &str)> {
    let (scheme, rest) = url.split_once("://")?;
    let authority_end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    let authority = &rest[..authority_end];
    if authority.is_empty() {
        return None;
    }
    Some((scheme, authority))
}

fn same_origin(left: &str, right: &str) -> bool {
    match (split_origin(left), split_origin(right)) {
        (Some((ls, la)), Some((rs, ra))) => {
            ls.eq_ignore_ascii_case(rs) && la.eq_ignore_ascii_case(ra)
        }
        _ => false,
    }
}

fn resolve_redirect(base: &str, location: &str) -> Result<String> {
    if location.starts_with("http://") || location.starts_with("https://") {
        return Ok(location.to_owned());
    }
    let (scheme, authority) = split_origin(base)
        .ok_or_else(|| format!("cannot resolve redirect against malformed URL {base:?}"))?;
    if location.starts_with("//") {
        return Ok(format!("{scheme}:{location}"));
    }
    if location.starts_with('/') {
        return Ok(format!("{scheme}://{authority}{location}"));
    }
    let path_start = scheme.len() + 3 + authority.len();
    let path_part = base[path_start..].split(['?', '#']).next().unwrap_or("/");
    let dir = match path_part.rfind('/') {
        Some(idx) => &path_part[..=idx],
        None => "/",
    };
    Ok(format!("{scheme}://{authority}{dir}{location}"))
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

fn validate_commit(commit: &str) -> Result<()> {
    if commit.len() != 40 || !commit.bytes().all(|c| c.is_ascii_hexdigit()) {
        return Err("Hugging Face returned an invalid commit ID".into());
    }
    Ok(())
}

fn validate_relative(value: &str) -> Result<()> {
    if value.is_empty()
        || value.contains(['\\', '\0'])
        || value
            .split('/')
            .any(|part| part.is_empty() || part == "." || part == ".." || part.contains(':'))
    {
        return Err(format!("invalid repository-relative path or revision: {value:?}").into());
    }
    Ok(())
}

fn is_companion(filename: &str) -> bool {
    let Some(stem) = filename.strip_suffix(".safetensors") else {
        return false;
    };
    let stem = stem.rsplit('/').next().unwrap_or(stem);
    if stem.len() == 64
        && stem
            .bytes()
            .all(|c| c.is_ascii_digit() || (b'a'..=b'f').contains(&c))
    {
        return true;
    }
    let Some((_, numbers)) = stem.rsplit_once("-data-") else {
        return false;
    };
    let bytes = numbers.as_bytes();
    bytes.len() == 8
        && &bytes[2..6] == b"-of-"
        && bytes[..2].iter().chain(&bytes[6..]).all(u8::is_ascii_digit)
}

fn is_canonical_primary(file: &str) -> bool {
    let segments: Vec<&str> = file.split('/').collect();
    segments.len() == 1 || (segments.len() == 2 && segments[1] == "model.safetensors")
}

fn choose_file(files: impl IntoIterator<Item = String>, requested: Option<&str>) -> Result<String> {
    if let Some(filename) = requested {
        validate_relative(filename)?;
        if !filename.ends_with(".safetensors") || is_companion(filename) {
            return Err("--filename must name a prepared .safetensors core".into());
        }
        return Ok(filename.to_owned());
    }
    let mut candidates: BTreeSet<String> = files
        .into_iter()
        .filter(|file| file.ends_with(".safetensors") && !is_companion(file))
        .filter(|file| is_canonical_primary(file))
        .collect();
    match candidates.len() {
        1 => {
            let filename = candidates.pop_first().unwrap();
            validate_relative(&filename)?;
            Ok(filename)
        }
        0 => Err(
            "revision contains no .safetensors core; choose a revision containing prepared Flare cores"
                .into(),
        ),
        _ => {
            let list: Vec<_> = candidates.into_iter().collect();
            Err(format!(
                "revision contains several .safetensors files; select one with --filename:\n  {}",
                list.join("\n  ")
            )
            .into())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn origin_check_isolates_auth_tokens_across_hosts_and_schemes() {
        assert!(same_origin(
            "https://huggingface.co/org/repo/resolve/abc/model.safetensors",
            "https://huggingface.co"
        ));
        assert!(same_origin(
            "HTTPS://HUGGINGFACE.CO/a",
            "https://huggingface.co"
        ));
        assert!(!same_origin(
            "https://us.aws.cdn.hf.co/blob",
            "https://huggingface.co"
        ));
        assert!(!same_origin(
            "http://huggingface.co/a",
            "https://huggingface.co"
        ));
        assert!(!same_origin(
            "http://127.0.0.1:9001/a",
            "http://127.0.0.1:9002"
        ));
    }

    #[test]
    fn content_range_and_redirect_helpers_parse_valid_and_reject_malformed_inputs() {
        assert_eq!(
            parse_content_range("bytes 0-65535/1048576").unwrap(),
            (0, 65535, Some(1048576))
        );
        assert_eq!(
            parse_content_range("bytes 8-4095/*").unwrap(),
            (8, 4095, None)
        );
        assert!(parse_content_range("items 0-10/20").is_err());
        assert!(parse_content_range("bytes 0-10").is_err());
        assert_eq!(
            resolve_redirect("http://127.0.0.1:8080/a/b", "/cdn/file").unwrap(),
            "http://127.0.0.1:8080/cdn/file"
        );
        assert_eq!(
            resolve_redirect("https://huggingface.co/a/b", "https://cdn.example/x").unwrap(),
            "https://cdn.example/x"
        );
    }
}
