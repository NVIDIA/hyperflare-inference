/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Assemble signed-payload core files from captured source ranges.
//!
//! Capture records where each semantic weight group's bytes live in the rank's
//! logical payload concatenation. This module turns those ranges into payload
//! files, computes their content identities over the exact payload bytes, and
//! records the initializers that place them back into allocations. It performs
//! no container framing or cache management of its own: payload
//! files use [`container`], publication uses [`crate::core::cache`], and the
//! caller owns signatures.

use std::collections::BTreeMap;
use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use crate::core::container::{self, Slice, Source, Writer as ContainerWriter};
use crate::core::protection::{compress_stream, EnvelopeBuilder};
use crate::core::schema::{self, wire};
use crate::core::{PayloadId, invalid};
use prost::Message;

#[cfg(test)]
#[path = "export_cache_tests.rs"]
mod cache_tests;

#[path = "export_metadata.rs"]
mod metadata;

fn io(context: &str, error: std::io::Error) -> crate::Error {
    format!("{context}: {error}").into()
}

/// One range of a payload, placed at `destination_offset` in `allocation`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CapturedSpan {
    pub allocation: String,
    pub destination_offset: u64,
    pub source_offset: u64,
    pub nbytes: u64,
}

/// One semantic payload to assemble from captured source ranges.
#[derive(Clone, Debug)]
pub struct CapturedGroup {
    pub name: String,
    /// Role the caller records in the signed payload descriptor.
    pub role: i32,
    /// Core-relative companion path, for example `weights/layer-000.safetensors`.
    pub relative: String,
    pub spans: Vec<CapturedSpan>,
}

/// One contiguous source file range in the rank's logical payload concatenation.
#[derive(Clone, Debug)]
pub struct CapturedSource {
    pub offset: u64,
    pub path: PathBuf,
    pub file_offset: u64,
    pub nbytes: u64,
}

#[derive(Clone, Debug)]
pub struct CapturedRank {
    pub rank: u32,
    pub groups: Vec<CapturedGroup>,
    pub sources: Vec<CapturedSource>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AssembledPayload {
    pub name: String,
    pub id: PayloadId,
    pub length: u64,
    pub role: i32,
    pub relative: String,
    pub path: PathBuf,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AssembledInitializer {
    pub allocation: String,
    pub destination_offset: u64,
    pub payload: PayloadId,
    pub payload_offset: u64,
    pub nbytes: u64,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AssembledRank {
    pub rank: u32,
    pub payloads: Vec<AssembledPayload>,
    pub initializers: Vec<AssembledInitializer>,
}

/// Positions reads inside the rank's logical payload concatenation.
struct Sources<'a> {
    parts: &'a [CapturedSource],
}

impl<'a> Sources<'a> {
    fn new(parts: &'a [CapturedSource]) -> Result<Self, crate::Error> {
        let mut end = 0;
        for part in parts {
            if part.offset < end || part.nbytes == 0 {
                return Err(invalid("captured sources must be ordered and nonempty"));
            }
            end = part
                .offset
                .checked_add(part.nbytes)
                .ok_or_else(|| invalid("captured source extent overflow"))?;
        }
        Ok(Self { parts })
    }

    fn copy(&self, offset: u64, length: u64, output: &mut impl Write) -> Result<(), crate::Error> {
        let end = offset
            .checked_add(length)
            .ok_or_else(|| invalid("captured source range overflow"))?;
        let mut cursor = offset;
        while cursor < end {
            let part = self
                .parts
                .iter()
                .find(|part| part.offset <= cursor && cursor < part.offset + part.nbytes)
                .ok_or_else(|| invalid("captured source range is not covered"))?;
            let available = (part.offset + part.nbytes - cursor).min(end - cursor);
            let mut file = File::open(&part.path).map_err(|e| io("open captured source", e))?;
            file.seek(SeekFrom::Start(part.file_offset + (cursor - part.offset)))
                .map_err(|e| io("seek captured source", e))?;
            let mut remaining = available;
            let mut buffer = vec![0u8; 1 << 20];
            while remaining > 0 {
                let chunk = remaining.min(buffer.len() as u64) as usize;
                file.read_exact(&mut buffer[..chunk])
                    .map_err(|e| io("read captured source", e))?;
                output
                    .write_all(&buffer[..chunk])
                    .map_err(|e| io("write payload", e))?;
                remaining -= chunk as u64;
            }
            cursor += available;
        }
        Ok(())
    }
}

/// Assemble every declared payload of every captured rank into `directory`.
///
/// Each payload's identity is the SHA-256 of its exact payload bytes, and its
/// file is the deterministic one-payload companion wrapper. Bytes that no span
/// covers stay absent: allocations are zero-filled on load.
pub fn assemble(
    directory: &Path,
    ranks: &[CapturedRank],
) -> Result<Vec<AssembledRank>, crate::Error> {
    let mut assembled = Vec::with_capacity(ranks.len());
    for rank in ranks {
        let sources = Sources::new(&rank.sources)?;
        let mut seen = std::collections::BTreeSet::new();
        let mut payloads = Vec::with_capacity(rank.groups.len());
        let mut initializers = Vec::new();
        for group in &rank.groups {
            if group.name.is_empty() || !seen.insert(group.relative.clone()) {
                return Err(invalid("duplicate or empty payload name"));
            }
            let length: u64 = group.spans.iter().try_fold(0u64, |total, span| {
                if span.nbytes == 0 {
                    return Err(invalid("payload span must be nonempty"));
                }
                total
                    .checked_add(span.nbytes)
                    .ok_or_else(|| invalid("payload length overflow"))
            })?;
            if length == 0 {
                return Err(invalid("payload has no spans"));
            }
            let path = directory.join(&group.relative);
            if let Some(parent) = path.parent() {
                std::fs::create_dir_all(parent).map_err(|e| io("create payload directory", e))?;
            }
            let staging = path.with_extension("payload");
            let mut output = OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&staging)
                .map_err(|e| io("create payload file", e))?;
            let mut hasher = Sha256::new();
            for span in &group.spans {
                let mut writer = HashingWriter {
                    inner: &mut output,
                    hasher: &mut hasher,
                };
                sources.copy(span.source_offset, span.nbytes, &mut writer)?;
            }
            output.sync_all().map_err(|e| io("sync payload file", e))?;
            drop(output);
            let id = PayloadId::from_bytes(hasher.finish());
            let staged = File::open(&staging).map_err(|e| io("open assembled payload", e))?;
            let companion = Slice::new(std::sync::Arc::new(staged), 0, length)?;
            let mut file = OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&path)
                .map_err(|e| io("create payload companion", e))?;
            container::write_companion(&mut file, &companion)?;
            file.sync_all()
                .map_err(|e| io("sync payload companion", e))?;
            std::fs::remove_file(&staging).map_err(|e| io("remove assembled payload", e))?;
            let mut payload_offset = 0;
            for span in &group.spans {
                initializers.push(AssembledInitializer {
                    allocation: span.allocation.clone(),
                    destination_offset: span.destination_offset,
                    payload: id,
                    payload_offset,
                    nbytes: span.nbytes,
                });
                payload_offset += span.nbytes;
            }
            payloads.push(AssembledPayload {
                name: group.name.clone(),
                id,
                length,
                role: group.role,
                relative: group.relative.clone(),
                path,
            });
        }
        assembled.push(AssembledRank {
            rank: rank.rank,
            payloads,
            initializers,
        });
    }
    Ok(assembled)
}

/// Where published payloads go: a plain directory or an immutable cache entry.
pub enum Destination<'a> {
    Directory(&'a Path),
    Cache(
        &'a crate::core::cache::Root,
        &'a mut crate::core::cache::Staging,
    ),
}

/// Stored byte source for a published payload.
///
/// [`PayloadSource::Slice`] holds an already-opened pinned slice; [`PayloadSource::Path`]
/// opens its file lazily only while verifying or installing that single payload so large
/// publications retain an `O(1)` number of open file descriptors.
#[derive(Clone)]
pub enum PayloadSource {
    Slice(Slice),
    Path {
        path: PathBuf,
        offset: u64,
        nbytes: u64,
    },
}

impl std::fmt::Debug for PayloadSource {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Slice(slice) => formatter
                .debug_struct("PayloadSource::Slice")
                .field("offset", &slice.offset())
                .field("nbytes", &slice.len())
                .finish(),
            Self::Path {
                path,
                offset,
                nbytes,
            } => formatter
                .debug_struct("PayloadSource::Path")
                .field("path", path)
                .field("offset", offset)
                .field("nbytes", nbytes)
                .finish(),
        }
    }
}

impl From<Slice> for PayloadSource {
    fn from(slice: Slice) -> Self {
        Self::Slice(slice)
    }
}

impl PayloadSource {
    /// Construct a lazy path-backed source covering `[offset, offset + nbytes)`.
    pub fn from_path(path: impl Into<PathBuf>, offset: u64, nbytes: u64) -> Self {
        Self::Path {
            path: path.into(),
            offset,
            nbytes,
        }
    }

    /// Construct a lazy path-backed source covering `[0, nbytes)` of a raw file.
    pub fn from_file(path: impl Into<PathBuf>, nbytes: u64) -> Self {
        Self::from_path(path, 0, nbytes)
    }

    /// Byte length declared for this source.
    pub fn len(&self) -> u64 {
        match self {
            Self::Slice(slice) => slice.len(),
            Self::Path { nbytes, .. } => *nbytes,
        }
    }

    /// Whether this source declares zero bytes.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Open a pinned [`Slice`] covering this source's declared byte range.
    ///
    /// For [`PayloadSource::Path`], the descriptor closes as soon as the returned
    /// [`Slice`] is dropped.
    pub fn open_slice(&self) -> Result<Slice, crate::Error> {
        match self {
            Self::Slice(slice) => Ok(slice.clone()),
            Self::Path {
                path,
                offset,
                nbytes,
            } => {
                let file = File::open(path).map_err(|e| io("open payload", e))?;
                Slice::new(std::sync::Arc::new(file), *offset, *nbytes)
            }
        }
    }

    /// Compute the SHA-256 identity of these payload bytes.
    pub fn digest(&self) -> Result<PayloadId, crate::Error> {
        self.open_slice()?.digest()
    }

    /// Stream these payload bytes into `output`.
    pub fn copy_to(&self, output: &mut impl Write) -> Result<(), crate::Error> {
        self.open_slice()?.copy_to(output)
    }

    /// Borrow the already-pinned [`Slice`] when this source holds one.
    pub fn as_slice(&self) -> Option<&Slice> {
        match self {
            Self::Slice(slice) => Some(slice),
            Self::Path { .. } => None,
        }
    }
}

/// One payload supplied by the caller as stored bytes.
///
/// Length comes from `source.len()`: the bytes hashed for verification are
/// the bytes published from that source range.
#[derive(Clone)]
pub struct PublishPayload {
    pub role: wire::PayloadRole,
    /// Core-relative companion path, or empty when the primary holds it.
    pub relative: String,
    pub source: PayloadSource,
    /// Identity the caller assigned from these bytes; publish refuses a mismatch.
    pub id: PayloadId,
    /// Primary tensor name for core-scoped payloads such as frontend assets.
    pub tensor: Option<String>,
}

/// Pin one file region as a publication source.
pub fn pin_file(path: &Path, nbytes: u64) -> Result<Slice, crate::Error> {
    let file = File::open(path).map_err(|e| io("open payload", e))?;
    Slice::new(std::sync::Arc::new(file), 0, nbytes)
}

/// One plaintext executable resource: a cubin or captured graph bytes.
#[derive(Clone, Debug)]
pub struct PublishResource {
    pub kind: wire::ExecutableKind,
    pub path: PathBuf,
    pub nbytes: u64,
}

pub struct PublishRank {
    /// Rank placement and execution geometry. `resources` must be empty.
    pub body: wire::RankBody,
    pub payloads: Vec<PublishPayload>,
    pub resources: Vec<PublishResource>,
}

pub struct PublishDeployment {
    pub body: wire::DeploymentBody,
    pub ranks: Vec<PublishRank>,
    /// Deployment-scoped payloads such as engram planes.
    pub payloads: Vec<PublishPayload>,
}

pub struct PublishRequest {
    pub core: wire::CoreBody,
    /// Core-scoped payloads such as frontend assets.
    pub payloads: Vec<PublishPayload>,
    pub deployments: Vec<PublishDeployment>,
    pub core_id: [u8; 32],
    pub public_key: [u8; 32],
    /// Accepted publisher namespace; must equal the signed publisher namespace.
    pub accepted: String,
    /// Reuse weight, tuned, and initial-state payloads already in the cache.
    pub no_weights: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PublishedPayload {
    pub id: PayloadId,
    pub nbytes: u64,
    pub role: i32,
    /// Companion path, or empty when the primary holds the payload.
    pub relative: String,
    /// Primary tensor name when the payload is embedded in the primary.
    pub tensor: Option<String>,
}

#[derive(Debug)]
pub struct Published {
    /// Serialized signed envelope, also written as the primary's manifest tensor.
    pub manifest: Vec<u8>,
    pub payloads: Vec<PublishedPayload>,
    pub directory: PathBuf,
}

/// Publish one prepared core in the directory canonical form.
///
/// Executable resources are stored as independent zstd frames; weight and state
/// payloads are installed verbatim after their bytes match the signed identity.
/// Bodies are committed and signed with the publisher key. Container framing,
/// content hashing, and cache publication come from their owning modules.
pub fn publish(
    request: &PublishRequest,
    key: &ring::signature::Ed25519KeyPair,
    destination: Destination<'_>,
) -> Result<Published, crate::Error> {
    publish_with(
        request,
        key,
        destination,
        &crate::startup::StartupProgress::stderr_rows(),
    )
}

/// Publish one prepared core in the directory canonical form, reporting phases to `progress`.
pub fn publish_with(
    request: &PublishRequest,
    key: &ring::signature::Ed25519KeyPair,
    destination: Destination<'_>,
    progress: &crate::startup::StartupProgress,
) -> Result<Published, crate::Error> {
    publish_inner(request, key, destination, None, progress)
}

/// Publish using immutable cached weight objects selected from a previous core.
///
/// The caller authenticates the previous core and checks weight-layout compatibility.
/// Weight sources must be the exact pinned slices of the supplied objects. Publication
/// links those objects without hashing their bytes; fresh data retains full verification.
pub fn publish_reusing_cached_weights(
    request: &PublishRequest,
    key: &ring::signature::Ed25519KeyPair,
    destination: Destination<'_>,
    weights: &[crate::core::cache::PayloadObject],
) -> Result<Published, crate::Error> {
    if !matches!(destination, Destination::Cache(_, _)) {
        return Err(invalid(
            "weight reuse requires publication into the core cache",
        ));
    }
    let progress = crate::startup::StartupProgress::stderr_rows();
    publish_inner(request, key, destination, Some(weights), &progress)
}

fn publish_inner(
    request: &PublishRequest,
    key: &ring::signature::Ed25519KeyPair,
    mut destination: Destination<'_>,
    weights: Option<&[crate::core::cache::PayloadObject]>,
    progress: &crate::startup::StartupProgress,
) -> Result<Published, crate::Error> {
    if request.deployments.is_empty() {
        return Err(invalid(
            "published cores require at least one deployment",
        ));
    }
    let preflight_phase = progress.phase("Validate core publication", None);
    preflight(request, &destination)?;
    let mut core = request.core.clone();
    core.format_version = schema::FORMAT_VERSION;
    core.core_id = request.core_id.to_vec();
    core.payloads.clear();
    core.deployments.clear();
    metadata::preflight(request, &core)?;
    preflight_phase.finish(format!("{} deployments", request.deployments.len()));
    let frontend_bytes = request.payloads.iter().map(|payload| payload.nbytes()).sum();
    let frontend_phase = progress.phase("Verify frontend payloads", Some(frontend_bytes));

    let mut catalog = schema::Catalog::new();
    let mut published: BTreeMap<PayloadId, PublishedPayload> = BTreeMap::new();
    let mut locations = Vec::new();
    let mut located: BTreeMap<PayloadId, ()> = BTreeMap::new();
    let mut primary: Vec<(String, Vec<u8>)> = Vec::new();
    let directory = match &destination {
        Destination::Directory(path) => path.to_path_buf(),
        Destination::Cache(_, staging) => staging.directory().to_path_buf(),
    };

    for payload in &request.payloads {
        let mut bytes = Vec::with_capacity(schema::size(payload.nbytes())?);
        payload.source.copy_to(&mut bytes)?;
        if bytes.len() as u64 != payload.nbytes() {
            return Err(invalid("payload length disagrees with its source slice"));
        }
        let id = PayloadId::of(&bytes);
        if id != payload.id {
            return Err(invalid(format!(
                "payload {} bytes do not match the assigned identity",
                payload.relative
            )));
        }
        let tensor = payload
            .tensor
            .clone()
            .ok_or_else(|| invalid("core payload requires a primary tensor name"))?;
        primary.push((tensor.clone(), bytes));
        let descriptor = wire::PayloadDescriptor {
            id: id.as_bytes().to_vec(),
            nbytes: payload.nbytes(),
        };
        core.payloads.push(descriptor.clone());
        catalog.insert(&descriptor)?;
        if located.insert(id, ()).is_none() {
            locations.push(wire::PayloadLocation {
                payload_id: id.as_bytes().to_vec(),
                file: String::new(),
                tensor: tensor.clone(),
                external_repository_id: 0,
            });
        }
        published.entry(id).or_insert(PublishedPayload {
            id,
            nbytes: payload.nbytes(),
            role: payload.role as i32,
            relative: String::new(),
            tensor: Some(tensor.clone()),
        });
        frontend_phase.advance_bytes(payload.nbytes());
    }

    frontend_phase.finish(format!("{frontend_bytes} bytes"));
    let mut resource_id = 1u64;
    let mut resource_ids = std::collections::BTreeSet::new();
    let mut deployments = Vec::new();
    let mut ranks = Vec::new();
    for (index, deployment) in request.deployments.iter().enumerate() {
        let mut body = deployment.body.clone();
        body.ranks.clear();
        body.payloads.clear();
        let mut metadata_budget = metadata::RankBudget::default();
        for rank in &deployment.ranks {
            let mut rank_body = rank.body.clone();
            rank_body.resources.clear();
            rank_body.payloads.clear();
            let executable_bytes = rank.resources.iter().map(|resource| resource.nbytes).sum();
            let executable_phase = progress.phase(
                &format!("Compress and publish rank {} executables", rank.body.rank),
                Some(executable_bytes),
            );
            let mut groups: Vec<(wire::ExecutableKind, Vec<usize>)> = Vec::new();
            for (position, resource) in rank.resources.iter().enumerate() {
                match groups.last_mut() {
                    Some((kind, indices)) if *kind == resource.kind => indices.push(position),
                    _ => groups.push((resource.kind, vec![position])),
                }
            }
            for (kind, indices) in groups {
                let name = match kind {
                    wire::ExecutableKind::Cubin => "kernels",
                    _ => "graphs",
                };
                let relative = format!(
                    "deployments/{}/rank-{}/{name}.safetensors",
                    body.deployment_id, rank_body.rank
                );
                let mut publish_state = ExecutablePublishState {
                    locations: &mut locations,
                    located: &mut located,
                    published: &published,
                };
                let group = publish_executable_group(
                    &ExecutableGroup {
                        resources: &rank.resources,
                        indices: &indices,
                        rank_id: rank_body.rank,
                        relative: &relative,
                    },
                    &mut resource_id,
                    &mut destination,
                    &mut publish_state,
                    &executable_phase,
                )?;
                let (id, payload_len, spans) = (group.id, group.nbytes, group.spans);
                let descriptor = wire::PayloadDescriptor {
                    id: id.as_bytes().to_vec(),
                    nbytes: payload_len,
                };
                rank_body.payloads.push(descriptor.clone());
                body.payloads.push(descriptor.clone());
                catalog.insert(&descriptor)?;
                published.entry(id).or_insert(PublishedPayload {
                    id,
                    nbytes: payload_len,
                    role: executable_role(kind),
                    relative: relative.clone(),
                    tensor: None,
                });
                let mut previous = 0u64;
                for (id_value, decoded_nbytes, stop, chunk_sha256) in spans {
                    rank_body.resources.push(wire::ExecutableResource {
                        resource_id: id_value,
                        kind: kind as i32,
                        stored: Some(wire::PayloadSlice {
                            payload_id: id.as_bytes().to_vec(),
                            offset: previous,
                            nbytes: stop - previous,
                        }),
                        decoded_nbytes,
                        chunk_nbytes: schema::MAX_CHUNK as u32,
                        chunk_sha256,
                    });
                    previous = stop;
                }
                if previous != payload_len {
                    return Err(invalid(
                        "executable payload length disagrees with its slices",
                    ));
                }
            }
            executable_phase.finish(format!("{executable_bytes} plaintext bytes"));
            let payload_bytes = rank.payloads.iter().map(|payload| payload.nbytes()).sum();
            let data_phase = progress.phase(
                &format!("{} rank {} data", if weights.is_some() { "Publish" } else { "Verify and publish" }, rank.body.rank),
                Some(payload_bytes),
            );
            let reused_bytes = install_phase_payloads(
                &rank.payloads,
                weights,
                &mut destination,
                &mut locations,
                &mut located,
                request.no_weights,
                &data_phase,
            )?;
            for payload in &rank.payloads {
                let id = payload.id;
                let descriptor = wire::PayloadDescriptor {
                    id: id.as_bytes().to_vec(),
                    nbytes: payload.nbytes(),
                };
                rank_body.payloads.push(descriptor.clone());
                body.payloads.push(descriptor.clone());
                catalog.insert(&descriptor)?;
                published.entry(id).or_insert(PublishedPayload {
                    id,
                    nbytes: payload.nbytes(),
                    role: payload.role as i32,
                    relative: payload.relative.clone(),
                    tensor: None,
                });
            }
            data_phase.finish(data_result(payload_bytes, reused_bytes));
            let ranks_count =
                u32::try_from(deployment.ranks.len()).map_err(|_| invalid("too many ranks"))?;
            schema::validate_rank(&rank_body, ranks_count, &mut catalog, &mut resource_ids)?;
            coalesce_initializers(&mut rank_body.initializers)?;
            if rank_body.compressed_prepared_weights.is_some()
                && let Some(weights) = super::prepared_weights::catalog(&rank_body)?
            {
                schema::validate_rank_prepared_weights(&rank_body, &weights)?;
            }
            super::prepared_weights::compact(&mut rank_body)?;
            let encoded = wire::RankBody::encode_to_vec(&rank_body);
            metadata_budget.include(&body.deployment_id, &rank_body, encoded.len(), false)?;
            body.ranks.push(wire::RankCommitment {
                rank: rank_body.rank,
                body_digest: crate::core::protection::sha256(&encoded).to_vec(),
            });
            ranks.push((index as u32, rank_body.rank, encoded));
        }
        let payload_bytes = deployment.payloads.iter().map(|payload| payload.nbytes()).sum();
        let data_phase = progress.phase(if weights.is_some() { "Publish shared data" } else { "Verify and publish shared data" }, Some(payload_bytes));
        let reused_bytes = install_phase_payloads(
            &deployment.payloads,
            weights,
            &mut destination,
            &mut locations,
            &mut located,
            request.no_weights,
            &data_phase,
        )?;
        for payload in &deployment.payloads {
            let id = payload.id;
            let descriptor = wire::PayloadDescriptor {
                id: id.as_bytes().to_vec(),
                nbytes: payload.nbytes(),
            };
            body.payloads.push(descriptor.clone());
            catalog.insert(&descriptor)?;
            published.entry(id).or_insert(PublishedPayload {
                id,
                nbytes: payload.nbytes(),
                role: payload.role as i32,
                relative: payload.relative.clone(),
                tensor: None,
            });
        }
        data_phase.finish(data_result(payload_bytes, reused_bytes));
        let encoded = wire::DeploymentBody::encode_to_vec(&body);
        schema::validate_deployment(&core, &body, &mut catalog)?;
        core.deployments.push(wire::DeploymentCommitment {
            deployment_id: body.deployment_id.clone(),
            body_digest: crate::core::protection::sha256(&encoded).to_vec(),
        });
        deployments.push((index as u32, encoded));
    }
    let metadata_phase = progress.phase("Sign and publish core metadata", None);
    schema::validate_core(&core)?;
    let mut builder = EnvelopeBuilder::new(
        wire::CoreBody::encode_to_vec(&core),
        request.public_key,
        request.core_id,
    )?;
    for (index, body) in deployments {
        builder.deployment(index, body)?;
    }
    for (index, rank, body) in ranks {
        builder.rank(index, rank, body)?;
    }
    let signed = builder.sign_envelope(key)?;
    let publisher = crate::runtime_core::Publisher {
        name: request
            .core
            .publisher
            .as_ref()
            .map(|p| p.namespace.clone())
            .unwrap_or_default(),
        namespace: core
            .publisher
            .as_ref()
            .map(|p| p.namespace.clone())
            .unwrap_or_default(),
        public_key: request.public_key,
        development: core.publisher.as_ref().is_some_and(|p| p.development),
    };
    for deployment in 0..request.deployments.len() {
        let verified = crate::core::protection::verify_with_bodies(
            &signed.manifest,
            signed.body_store(),
            std::slice::from_ref(&publisher),
            crate::core::protection::Selection::Deployment {
                deployment,
                rank: None,
            },
        )?;
        verified.authorize(&request.accepted)?;
    }
    let set = wire::LocationSet {
        version: schema::FORMAT_VERSION,
        locations,
        available_deployments: request
            .deployments
            .iter()
            .map(|deployment| deployment.body.deployment_id.clone())
            .collect(),
        external_repositories: vec![],
    };
    schema::validate_locations(&set)?;
    let primary_nbytes = match &mut destination {
        Destination::Directory(root) => write_primary(root, &signed, &set, &primary)?,
        Destination::Cache(_, staging) => {
            write_primary_to_file(&staging.directory().join("model.safetensors"), &signed, &set, &primary)?
        }
    };
    metadata_phase.finish(format!("{primary_nbytes} metadata bytes"));
    let mut published: Vec<PublishedPayload> = published.into_values().collect();
    published.sort_by(|left, right| left.id.cmp(&right.id));
    Ok(Published {
        manifest: signed.manifest,
        payloads: published,
        directory,
    })
}

/// Publish a fully built staging directory at `destination` with one atomic
/// no-replace rename, then make the parent entry durable.
///
/// Shared by the cache entry export and by exports without a configured cache,
/// so both have identical durability and no-replacement semantics.
pub fn publish_staged_directory(staging: &Path, destination: &Path) -> Result<(), crate::Error> {
    let parent = destination
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    std::fs::create_dir_all(parent).map_err(|e| io("create export parent", e))?;
    crate::core::cache::synchronize(staging)?;
    crate::core::cache::rename_noreplace(staging, destination).map_err(|error| {
        invalid(format!(
            "publish staged directory at {}: {error}",
            destination.display()
        ))
    })?;
    sync_parent(destination)
}

pub fn sync_destination_parent(path: &Path) -> Result<(), crate::Error> {
    sync_parent(path)
}

fn sync_parent(path: &Path) -> Result<(), crate::Error> {
    let parent = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    crate::core::cache::syncdir(parent)
}

fn next_temp_id() -> u64 {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}

fn write_primary(
    root: &Path,
    signed: &crate::core::protection::SignedEnvelope,
    set: &wire::LocationSet,
    payloads: &[(String, Vec<u8>)],
) -> Result<u64, crate::Error> {
    let temporary = root.join(".model.safetensors.tmp");
    if root.join("model.safetensors").exists() {
        return Err(invalid("primary already exists in the export directory"));
    }
    let result = write_primary_to_file(&temporary, signed, set, payloads);
    let nbytes = match result {
        Ok(nbytes) => nbytes,
        Err(error) => {
            let _ = std::fs::remove_file(&temporary);
            return Err(error);
        }
    };
    if let Err(error) = std::fs::hard_link(&temporary, root.join("model.safetensors")) {
        let _ = std::fs::remove_file(&temporary);
        return Err(io("publish primary", error));
    }
    std::fs::remove_file(&temporary).map_err(|e| io("remove staged primary", e))?;
    Ok(nbytes)
}

fn write_primary_to_file(
    path: &Path,
    signed: &crate::core::protection::SignedEnvelope,
    set: &wire::LocationSet,
    payloads: &[(String, Vec<u8>)],
) -> Result<u64, crate::Error> {
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(|e| io("create staged primary", e))?;
    let mut writer = ContainerWriter::new(&mut file, container::PAYLOAD_FORMAT)?;
    writer.add(
        crate::core::reader::MANIFEST,
        signed.manifest.len() as u64,
        Source::Bytes(signed.manifest.clone()),
    )?;
    let locations = wire::LocationSet::encode_to_vec(set);
    writer.add(
        crate::core::reader::LOCATIONS,
        locations.len() as u64,
        Source::Bytes(locations),
    )?;
    for (sha256, bytes) in &signed.external_bodies {
        let name = crate::core::reader::external_body_tensor(sha256);
        writer.add(&name, bytes.len() as u64, Source::Bytes(bytes.clone()))?;
    }
    for (name, bytes) in payloads {
        writer.add(name, bytes.len() as u64, Source::Bytes(bytes.clone()))?;
    }
    writer.finish()?;
    file.sync_all().map_err(|e| io("sync staged primary", e))?;
    let nbytes = file
        .metadata()
        .map_err(|e| io("stat staged primary", e))?
        .len();
    Ok(nbytes)
}

/// Plaintext wave budget for parallel executable compression.
///
/// Peak RAM per multi-item wave includes this buffered output plus up to
/// `MAX_PAYLOAD_INSTALL_WORKERS` concurrent zstd level-3 (`WINDOW_LOG = 23`)
/// encoders, `schema::MAX_CHUNK` (4 MiB) `ChunkHasher` buffers, and 1 MiB input
/// buffers (typically ~100-135 MiB `VmHWM` on compressible cubins/graphs, and
/// higher on incompressible inputs).
const EXECUTABLE_COMPRESS_WAVE_BYTES: u64 = 128 << 20;
/// Individual executable resources above this plaintext size compress via a temp spill file.
const EXECUTABLE_SPILL_THRESHOLD_BYTES: u64 = 32 << 20;

type ExecutableSpan = (u64, u64, u64, Vec<Vec<u8>>);

struct TempFileGuard {
    path: Option<PathBuf>,
}

impl TempFileGuard {
    fn new(path: PathBuf) -> Self {
        Self { path: Some(path) }
    }

    fn path(&self) -> &Path {
        self.path.as_deref().expect("temp file guard is armed")
    }

    fn disarm(&mut self) {
        self.path = None;
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if let Some(path) = self.path.take() {
            let _ = std::fs::remove_file(path);
        }
    }
}

/// Guards a temporary spill file and, for cache exports, its staging transaction lease.
///
/// Field declaration order is load-bearing: `file` drops before `_transaction` so the
/// spill file is unlinked before its staging lock is released for `Root::collect()`.
struct SpillFileGuard {
    file: TempFileGuard,
    _transaction: Option<crate::core::cache::Transaction>,
}

impl SpillFileGuard {
    fn path(&self) -> &Path {
        self.file.path()
    }
}

#[derive(Clone, Copy)]
enum SpillTarget<'a> {
    Cache(&'a crate::core::cache::Root),
    Directory(&'a Path),
}

fn create_spill_file(
    target: SpillTarget<'_>,
    rank_id: u32,
    position: usize,
) -> Result<(File, SpillFileGuard), crate::Error> {
    match target {
        SpillTarget::Cache(root) => {
            let transaction = crate::core::cache::Transaction::begin(root)?;
            let spill_path = transaction.staging_file("incoming")?;
            let file = OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&spill_path)
                .map_err(|e| io("create executable compression spill", e))?;
            Ok((
                file,
                SpillFileGuard {
                    file: TempFileGuard::new(spill_path),
                    _transaction: Some(transaction),
                },
            ))
        }
        SpillTarget::Directory(dir) => {
            let spill_path = dir.join(format!(
                ".compress-r{rank_id}-{position}-{}-{}.tmp",
                std::process::id(),
                next_temp_id()
            ));
            let file = OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&spill_path)
                .map_err(|e| io("create executable compression spill", e))?;
            Ok((
                file,
                SpillFileGuard {
                    file: TempFileGuard::new(spill_path),
                    _transaction: None,
                },
            ))
        }
    }
}

enum CompressedExecutable {
    Memory(Vec<u8>),
    File(SpillFileGuard),
}

struct StreamingIoWriter<'a> {
    inner: &'a mut crate::core::cache::StreamingPayloadWriter,
    error: Option<crate::Error>,
}

impl<'a> StreamingIoWriter<'a> {
    fn new(inner: &'a mut crate::core::cache::StreamingPayloadWriter) -> Self {
        Self { inner, error: None }
    }
}

impl Write for StreamingIoWriter<'_> {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        if let Err(error) = self.inner.write_all(bytes) {
            self.error = Some(error);
            return Err(std::io::Error::other("streaming payload write failed"));
        }
        Ok(bytes.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

struct ExecutableGroup<'a> {
    resources: &'a [PublishResource],
    indices: &'a [usize],
    rank_id: u32,
    relative: &'a str,
}

#[derive(Clone, Copy)]
struct ExecutableWaveLimits {
    wave_bytes: u64,
    spill_threshold: u64,
}

struct ExecutablePublishState<'a> {
    locations: &'a mut Vec<wire::PayloadLocation>,
    located: &'a mut BTreeMap<PayloadId, ()>,
    published: &'a BTreeMap<PayloadId, PublishedPayload>,
}

struct ExecutableGroupResult {
    id: PayloadId,
    nbytes: u64,
    spans: Vec<ExecutableSpan>,
}

fn compress_executable_group_with_limits(
    group: &ExecutableGroup<'_>,
    resource_id: &mut u64,
    spill_target: SpillTarget<'_>,
    writer: &mut dyn Write,
    progress: &crate::startup::Phase,
    limits: ExecutableWaveLimits,
) -> Result<(u64, Vec<ExecutableSpan>), crate::Error> {
    let resources = group.resources;
    let indices = group.indices;
    let rank_id = group.rank_id;
    let wave_bytes = limits.wave_bytes;
    let spill_threshold = limits.spill_threshold;
    let mut stored_end = 0u64;
    let mut spans = Vec::with_capacity(indices.len());
    let mut cursor = 0usize;
    while cursor < indices.len() {
        let mut end = cursor;
        let mut wave_mem_bytes = 0u64;
        let mut wave_spills = 0usize;
        while end < indices.len() {
            let nbytes = resources[indices[end]].nbytes;
            let spills = nbytes > spill_threshold;
            let mem_cost = if spills { 0 } else { nbytes };
            let spill_cost = usize::from(spills);
            if end > cursor
                && (wave_mem_bytes.saturating_add(mem_cost) > wave_bytes
                    || wave_spills + spill_cost > MAX_PAYLOAD_INSTALL_WORKERS)
            {
                break;
            }
            wave_mem_bytes = wave_mem_bytes.saturating_add(mem_cost);
            wave_spills += spill_cost;
            end += 1;
        }
        let wave = &indices[cursor..end];
        if wave.len() == 1 {
            let resource = &resources[wave[0]];
            progress.detail(format!("compressing {}", resource.path.display()));
            let compressed = compress_stream(
                std::io::BufReader::new(
                    File::open(&resource.path)
                        .map_err(|e| io("open executable plaintext", e))?,
                ),
                resource.nbytes,
                writer,
            )?;
            stored_end = stored_end
                .checked_add(compressed.stored_nbytes)
                .ok_or_else(|| invalid("executable payload length overflow"))?;
            spans.push((
                *resource_id,
                resource.nbytes,
                stored_end,
                compressed.chunk_sha256,
            ));
            *resource_id += 1;
            progress.advance_bytes(resource.nbytes);
        } else {
            progress.detail(format!("compressing {} executables", wave.len()));
            let weights: Vec<u64> = wave.iter().map(|&pos| resources[pos].nbytes).collect();
            let compressed_wave = run_payload_workers(
                wave.len(),
                MAX_PAYLOAD_INSTALL_WORKERS,
                |slot| weights[slot],
                |slot| {
                    let position = wave[slot];
                    let resource = &resources[position];
                    let reader = std::io::BufReader::new(
                        File::open(&resource.path)
                            .map_err(|e| io("open executable plaintext", e))?,
                    );
                    if resource.nbytes <= spill_threshold {
                        let mut buffer = Vec::new();
                        let compressed = compress_stream(reader, resource.nbytes, &mut buffer)?;
                        Ok((CompressedExecutable::Memory(buffer), compressed))
                    } else {
                        let (file, guard) = create_spill_file(spill_target, rank_id, position)?;
                        let mut buffered = std::io::BufWriter::with_capacity(
                            container::IO_CHUNK,
                            file,
                        );
                        let compressed = compress_stream(reader, resource.nbytes, &mut buffered)?;
                        buffered
                            .flush()
                            .map_err(|e| io("flush executable compression spill", e))?;
                        drop(buffered);
                        Ok((CompressedExecutable::File(guard), compressed))
                    }
                },
                |error| io("spawn executable compression worker", error),
                || invalid("executable compression worker panicked"),
            )?;
            for (slot, (blob, compressed)) in compressed_wave.into_iter().enumerate() {
                let resource = &resources[wave[slot]];
                match blob {
                    CompressedExecutable::Memory(bytes) => {
                        if bytes.len() as u64 != compressed.stored_nbytes {
                            return Err(invalid(
                                "compressed executable length disagrees with recorded frame size",
                            ));
                        }
                        writer
                            .write_all(&bytes)
                            .map_err(|e| io("write compressed executable", e))?;
                    }
                    CompressedExecutable::File(guard) => {
                        let mut file = File::open(guard.path())
                            .map_err(|e| io("open executable compression spill", e))?;
                        let copied = std::io::copy(&mut file, writer)
                            .map_err(|e| io("copy compressed executable spill", e))?;
                        if copied != compressed.stored_nbytes {
                            return Err(invalid(
                                "compressed executable spill length disagrees with recorded frame size",
                            ));
                        }
                    }
                }
                stored_end = stored_end
                    .checked_add(compressed.stored_nbytes)
                    .ok_or_else(|| invalid("executable payload length overflow"))?;
                spans.push((
                    *resource_id,
                    resource.nbytes,
                    stored_end,
                    compressed.chunk_sha256,
                ));
                *resource_id += 1;
                progress.advance_bytes(resource.nbytes);
            }
        }
        cursor = end;
    }
    Ok((stored_end, spans))
}

fn publish_executable_group(
    group: &ExecutableGroup<'_>,
    resource_id: &mut u64,
    destination: &mut Destination<'_>,
    state: &mut ExecutablePublishState<'_>,
    progress: &crate::startup::Phase,
) -> Result<ExecutableGroupResult, crate::Error> {
    let default_limits = ExecutableWaveLimits {
        wave_bytes: EXECUTABLE_COMPRESS_WAVE_BYTES,
        spill_threshold: EXECUTABLE_SPILL_THRESHOLD_BYTES,
    };
    match destination {
        Destination::Cache(root, staging) => {
            let mut compressed_meta = None;
            let captured = root.capture_streaming_payload(|stream_writer| {
                let mut adapter = StreamingIoWriter::new(stream_writer);
                let result = compress_executable_group_with_limits(
                    group,
                    resource_id,
                    SpillTarget::Cache(root),
                    &mut adapter,
                    progress,
                    default_limits,
                );
                if let Some(error) = adapter.error.take() {
                    return Err(error);
                }
                compressed_meta = Some(result?);
                Ok(())
            })?;
            let (stored_end, spans) = compressed_meta
                .ok_or_else(|| invalid("executable compression did not complete"))?;
            let Some((object, payload_len)) = captured else {
                return Err(invalid("executable payload is empty"));
            };
            if payload_len != stored_end {
                return Err(invalid(
                    "executable payload length disagrees with its stored ranges",
                ));
            }
            let id = object.id();
            if !state.located.contains_key(&id) {
                staging.link(&object, group.relative)?;
                state.locations.push(wire::PayloadLocation {
                    payload_id: id.as_bytes().to_vec(),
                    file: group.relative.to_string(),
                    tensor: container::COMPANION_TENSOR.to_string(),
                    external_repository_id: 0,
                });
                state.located.insert(id, ());
            } else if state
                .published
                .get(&id)
                .is_none_or(|payload| payload.nbytes != payload_len)
            {
                return Err(invalid(format!(
                    "executable payload {} length differs from its first occurrence",
                    id
                )));
            }
            Ok(ExecutableGroupResult {
                id,
                nbytes: payload_len,
                spans,
            })
        }
        Destination::Directory(root) => {
            let scratch_path = root.join(format!(
                ".sealing-r{}-{}-{}-{}",
                group.rank_id,
                group.indices[0],
                std::process::id(),
                next_temp_id()
            ));
            let mut file = OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&scratch_path)
                .map_err(|e| io("create executable payload", e))?;
            let mut scratch = TempFileGuard::new(scratch_path);
            let placeholder = [0u8; container::ALIGNMENT as usize];
            file.write_all(&placeholder)
                .map_err(|e| io("write executable companion placeholder", e))?;
            let mut buffered = std::io::BufWriter::with_capacity(container::IO_CHUNK, file);
            let mut hasher = Sha256::new();
            let (stored_end, spans) = {
                let mut writer = HashingWriter {
                    inner: &mut buffered,
                    hasher: &mut hasher,
                };
                compress_executable_group_with_limits(
                    group,
                    resource_id,
                    SpillTarget::Directory(root),
                    &mut writer,
                    progress,
                    default_limits,
                )?
            };
            buffered
                .flush()
                .map_err(|e| io("flush executable payload", e))?;
            let mut file = buffered
                .into_inner()
                .map_err(|e| io("finish executable payload buffer", e.into_error()))?;
            let total_len = file
                .metadata()
                .map_err(|e| io("stat executable payload", e))?
                .len();
            let payload_len = total_len
                .checked_sub(container::ALIGNMENT)
                .ok_or_else(|| invalid("executable companion shorter than header"))?;
            if payload_len != stored_end {
                return Err(invalid(
                    "executable payload length disagrees with its stored ranges",
                ));
            }
            if payload_len == 0 {
                return Err(invalid("executable payload is empty"));
            }
            let id = PayloadId::from_bytes(hasher.finish());
            if !state.located.contains_key(&id) {
                progress.detail(format!(
                    "verifying and installing {payload_len} compressed bytes"
                ));
                let prefix = container::companion_prefix(payload_len)?;
                if prefix.len() as u64 != container::ALIGNMENT {
                    return Err(invalid(format!(
                        "companion prefix length {} differs from alignment {}",
                        prefix.len(),
                        container::ALIGNMENT
                    )));
                }
                file.seek(SeekFrom::Start(0))
                    .map_err(|e| io("seek executable companion header", e))?;
                file.write_all(&prefix)
                    .map_err(|e| io("write executable companion header", e))?;
                file.sync_all()
                    .map_err(|e| io("sync executable companion", e))?;
                drop(file);
                let dest = root.join(group.relative);
                if let Some(parent) = dest.parent() {
                    std::fs::create_dir_all(parent)
                        .map_err(|e| io("create payload directory", e))?;
                }
                match std::fs::hard_link(scratch.path(), &dest) {
                    Ok(()) => {}
                    Err(error) if crate::core::cache::is_hardlink_refusal(&error) => {
                        crate::core::cache::rename_noreplace(scratch.path(), &dest)
                            .map_err(|e| io("rename executable companion", e))?;
                        scratch.disarm();
                    }
                    Err(error) => return Err(io("link executable companion", error)),
                }
                sync_parent(&dest)?;
                // Verify the published companion on disk against the signed identity.
                let verify = (|| -> Result<(), crate::Error> {
                    let published_file = File::open(&dest).map_err(|e| io("open companion", e))?;
                    let slice = Slice::new(
                        std::sync::Arc::new(published_file),
                        container_base(&dest)?,
                        payload_len,
                    )?;
                    if slice.digest()? != id {
                        return Err(invalid("payload bytes do not match their identity"));
                    }
                    Ok(())
                })();
                if let Err(error) = verify {
                    let _ = std::fs::remove_file(&dest);
                    return Err(error);
                }
                state.locations.push(wire::PayloadLocation {
                    payload_id: id.as_bytes().to_vec(),
                    file: group.relative.to_string(),
                    tensor: container::COMPANION_TENSOR.to_string(),
                    external_repository_id: 0,
                });
                state.located.insert(id, ());
            } else {
                drop(file);
                if state
                    .published
                    .get(&id)
                    .is_none_or(|payload| payload.nbytes != payload_len)
                {
                    return Err(invalid(format!(
                        "executable payload {} length differs from its first occurrence",
                        id
                    )));
                }
            }
            Ok(ExecutableGroupResult {
                id,
                nbytes: payload_len,
                spans,
            })
        }
    }
}

/// Merge adjacent initializer runs without changing their covered bytes or order.
///
/// Merge initializer runs without changing the acceptance of invalid records. Only
/// exact source and destination continuity for one allocation, payload, and
/// role is merged; holes, overlaps, and non-adjacent runs stay distinct.
pub fn coalesce_initializers(
    initializers: &mut Vec<wire::Initializer>,
) -> Result<(), crate::Error> {
    let mut merged = Vec::with_capacity(initializers.len());
    for initializer in initializers.drain(..) {
        let length = match merged.last() {
            Some(previous) => initializer_merge_length(previous, &initializer)?,
            None => None,
        };
        if let Some(length) = length {
            let previous = merged
                .last_mut()
                .expect("initializer merge requires a previous run");
            previous
                .source
                .as_mut()
                .and_then(|source| source.slice.as_mut())
                .expect("validated initializer has a source slice")
                .nbytes = length;
        } else {
            merged.push(initializer);
        }
    }
    merged.shrink_to_fit();
    *initializers = merged;
    Ok(())
}

fn initializer_merge_length(
    previous: &wire::Initializer,
    next: &wire::Initializer,
) -> Result<Option<u64>, crate::Error> {
    let Some(previous_source) = previous
        .source
        .as_ref()
        .and_then(|source| source.slice.as_ref())
    else {
        return Ok(None);
    };
    let Some(next_source) = next.source.as_ref().and_then(|source| source.slice.as_ref()) else {
        return Ok(None);
    };
    if previous_source.nbytes == 0 || next_source.nbytes == 0
        || previous.allocation != next.allocation
        || previous.source.as_ref().map(|source| source.role) != next.source.as_ref().map(|source| source.role)
        || previous_source.payload_id != next_source.payload_id
    {
        return Ok(None);
    }
    let source_end = previous_source
        .offset
        .checked_add(previous_source.nbytes)
        .ok_or_else(|| invalid("initializer source range overflow"))?;
    let destination_end = previous
        .destination_offset
        .checked_add(previous_source.nbytes)
        .ok_or_else(|| invalid("initializer destination range overflow"))?;
    if source_end != next_source.offset || destination_end != next.destination_offset {
        return Ok(None);
    }
    previous_source
        .nbytes
        .checked_add(next_source.nbytes)
        .map(Some)
        .ok_or_else(|| invalid("initializer length overflow"))
}

/// Validate every destination path and name before any file is created.
fn preflight(request: &PublishRequest, destination: &Destination<'_>) -> Result<(), crate::Error> {
    let mut paths = std::collections::BTreeSet::new();
    let mut tensors = std::collections::BTreeSet::new();
    // Core-scoped payloads are embedded in the primary as named tensors:
    // they have no companion path and must not touch the filesystem here.
    for payload in &request.payloads {
        if !payload.relative.is_empty() {
            return Err(invalid(
                "core payloads are embedded and have no companion path",
            ));
        }
        let tensor = payload
            .tensor
            .as_ref()
            .ok_or_else(|| invalid("core payload requires a primary tensor name"))?;
        container::validate_tensor_name(tensor)?;
        if !tensors.insert(tensor.clone()) {
            return Err(invalid("duplicate core payload tensor name"));
        }
        if payload.nbytes() == 0 {
            return Err(invalid("core payload has no bytes"));
        }
    }
    for deployment in &request.deployments {
        safe_id(&deployment.body.deployment_id, "deployment id")?;
        for payload in deployment
            .ranks
            .iter()
            .flat_map(|rank| rank.payloads.iter())
            .chain(deployment.payloads.iter())
        {
            container::validate_relative_path(&payload.relative).map_err(|error| {
                invalid(format!(
                    "payload destination {:?} is invalid: {error}",
                    payload.relative
                ))
            })?;
            schema::location_path(&payload.relative).map_err(|error| {
                invalid(format!(
                    "payload destination {:?} is invalid: {error}",
                    payload.relative
                ))
            })?;
            if !paths.insert(payload.relative.clone()) {
                return Err(invalid(format!(
                    "duplicate payload destination {:?}",
                    payload.relative
                )));
            }
            if destination.exists(&payload.relative) {
                return Err(invalid(format!(
                    "payload destination {:?} already exists",
                    payload.relative
                )));
            }
        }
    }
    if matches!(destination, Destination::Directory(root) if root.join("model.safetensors").exists())
    {
        return Err(invalid("primary already exists in the export directory"));
    }
    Ok(())
}

/// Identifiers embedded in generated paths are restricted to safe components.
fn safe_id(value: &str, what: &str) -> Result<(), crate::Error> {
    let safe = !value.is_empty()
        && value.len() <= 128
        && value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'-'))
        && !value.starts_with('.');
    if safe {
        Ok(())
    } else {
        Err(invalid(format!("{what} is not a safe path component")))
    }
}

impl Destination<'_> {
    fn exists(&self, relative: &str) -> bool {
        match self {
            Destination::Directory(root) => root.join(relative).exists(),
            Destination::Cache(_, staging) => staging.directory().join(relative).exists(),
        }
    }
}

fn executable_role(kind: wire::ExecutableKind) -> i32 {
    match kind {
        wire::ExecutableKind::Cubin => wire::PayloadRole::Kernels as i32,
        _ => wire::PayloadRole::Graphs as i32,
    }
}

impl PublishPayload {
    /// Construct a lazy path-backed [`PublishPayload`] without opening a file descriptor.
    pub fn from_path(
        role: wire::PayloadRole,
        relative: impl Into<String>,
        path: impl Into<PathBuf>,
        offset: u64,
        nbytes: u64,
        id: PayloadId,
        tensor: Option<String>,
    ) -> Self {
        Self {
            role,
            relative: relative.into(),
            source: PayloadSource::from_path(path, offset, nbytes),
            id,
            tensor,
        }
    }

    fn nbytes(&self) -> u64 {
        self.source.len()
    }

    fn digest(&self) -> Result<PayloadId, crate::Error> {
        self.source.digest()
    }
}

fn verify_slice(
    slice: &Slice,
    expected: PayloadId,
    relative: &str,
) -> Result<PayloadId, crate::Error> {
    let actual = slice.digest()?;
    if actual != expected {
        return Err(invalid(format!(
            "payload {relative} bytes do not match the assigned identity"
        )));
    }
    Ok(actual)
}

fn verify_payload_source(payload: &PublishPayload) -> Result<PayloadId, crate::Error> {
    let actual = payload.digest()?;
    if actual != payload.id {
        return Err(invalid(format!(
            "payload {} bytes do not match the assigned identity",
            payload.relative
        )));
    }
    Ok(actual)
}

/// Positional reader over a pinned safetensors payload slice.
struct SliceReader<'a> {
    slice: &'a Slice,
    position: u64,
}

impl Read for SliceReader<'_> {
    fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
        if self.position >= self.slice.len() {
            return Ok(0);
        }
        let length = (self.slice.len() - self.position).min(buffer.len() as u64) as usize;
        self.slice
            .read_at(self.position, &mut buffer[..length])
            .map_err(|error| std::io::Error::other(error.to_string()))?;
        self.position += length as u64;
        Ok(length)
    }
}

fn data_result(total: u64, reused: u64) -> String {
    if reused == 0 {
        format!("{total} source bytes verified")
    } else {
        format!(
            "{reused} cached weight bytes reused, {} fresh bytes verified",
            total - reused
        )
    }
}

/// Maximum concurrent payload workers in one assembly or publication phase.
pub const MAX_PAYLOAD_INSTALL_WORKERS: usize = 8;

/// Execute `work(index)` across up to `max_workers` scoped threads ordered by
/// descending `weight(index)`, returning outputs in `0..len` declared order.
///
/// Scheduling stops after the first worker error, panic, or thread-spawn failure
/// so remaining queued items do not start. Single-item inputs execute inline
/// without spawning threads.
pub fn run_payload_workers<T, E>(
    len: usize,
    max_workers: usize,
    weight: impl Fn(usize) -> u64,
    work: impl Fn(usize) -> std::result::Result<T, E> + Sync,
    on_spawn_error: impl FnOnce(std::io::Error) -> E,
    on_panic: impl Fn() -> E + Sync,
) -> std::result::Result<Vec<T>, E>
where
    T: Send,
    E: Send,
{
    use std::sync::{
        Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    };

    if len == 0 {
        return Ok(Vec::new());
    }
    let workers = std::thread::available_parallelism()
        .map_or(1, |available| available.get())
        .min(max_workers.max(1))
        .min(len)
        .max(1);
    let mut order: Vec<usize> = (0..len).collect();
    order.sort_by_key(|&index| std::cmp::Reverse(weight(index)));
    if workers == 1 {
        let mut results: Vec<Option<T>> = (0..len).map(|_| None).collect();
        for index in order {
            let run_one = std::panic::AssertUnwindSafe(|| work(index));
            let value = std::panic::catch_unwind(run_one).unwrap_or_else(|_| Err(on_panic()))?;
            results[index] = Some(value);
        }
        return Ok(results
            .into_iter()
            .map(|slot| slot.expect("every payload item visited"))
            .collect());
    }

    let cursor = AtomicUsize::new(0);
    let stopped = AtomicBool::new(false);
    let results: Mutex<Vec<Option<T>>> = Mutex::new((0..len).map(|_| None).collect());
    let failure: Mutex<Option<E>> = Mutex::new(None);
    let mut spawn_error = None;

    std::thread::scope(|scope| {
        for _ in 0..workers {
            let worker = std::thread::Builder::new().spawn_scoped(scope, || loop {
                if stopped.load(Ordering::Acquire) {
                    break;
                }
                let Some(&index) = order.get(cursor.fetch_add(1, Ordering::Relaxed)) else {
                    break;
                };
                if stopped.load(Ordering::Acquire) {
                    break;
                }
                let run_one = std::panic::AssertUnwindSafe(|| work(index));
                let outcome = std::panic::catch_unwind(run_one).unwrap_or_else(|_| Err(on_panic()));
                match outcome {
                    Ok(value) => {
                        results.lock().expect("payload worker result mutex")[index] = Some(value);
                    }
                    Err(error) => {
                        stopped.store(true, Ordering::Release);
                        failure
                            .lock()
                            .expect("payload worker failure mutex")
                            .get_or_insert(error);
                        break;
                    }
                }
            });
            if let Err(error) = worker {
                stopped.store(true, Ordering::Release);
                spawn_error = Some(error);
                break;
            }
        }
    });

    if let Some(error) = spawn_error {
        return Err(on_spawn_error(error));
    }
    if let Some(error) = failure.into_inner().expect("payload worker failure mutex") {
        return Err(error);
    }
    Ok(results
        .into_inner()
        .expect("payload worker result mutex")
        .into_iter()
        .map(|slot| slot.expect("every payload worker item must record a result"))
        .collect())
}

/// Install or re-verify one data phase's payloads and record their locations
/// in listed order. Returns the cached weight bytes linked without hashing.
///
/// Cache publication and directory installations run their payloads concurrently;
/// locations are recorded in listed order.
fn install_phase_payloads(
    payloads: &[PublishPayload],
    weights: Option<&[crate::core::cache::PayloadObject]>,
    destination: &mut Destination<'_>,
    locations: &mut Vec<wire::PayloadLocation>,
    located: &mut BTreeMap<PayloadId, ()>,
    no_weights: bool,
    phase: &crate::startup::Phase,
) -> Result<u64, crate::Error> {
    if let Destination::Cache(root, staging) = destination {
        return install_cache_phase_payloads(
            payloads, weights, root, staging, locations, located, no_weights, phase,
        );
    }
    let directory = match destination {
        Destination::Directory(root) if weights.is_none() && !no_weights => Some(*root),
        _ => None,
    };
    let Some(root) = directory else {
        let mut reused_bytes = 0;
        for payload in payloads {
            phase.detail(format!("{} ({} bytes)", payload.relative, payload.nbytes()));
            let id = payload.id;
            if reuse_weight(payload, weights, destination, locations, located.contains_key(&id))? {
                reused_bytes += payload.nbytes();
                located.insert(id, ());
            } else if located.contains_key(&id) {
                verify_payload_source(payload)?;
            } else {
                install_payload(payload, destination, locations, no_weights)?;
                located.insert(id, ());
            }
            phase.advance_bytes(payload.nbytes());
        }
        return Ok(reused_bytes);
    };
    // The first occurrence of an identity installs it; later occurrences only
    // prove their own source bytes, as in sequential publication.
    let installs: Vec<bool> = payloads
        .iter()
        .map(|payload| located.insert(payload.id, ()).is_none())
        .collect();
    run_payload_workers(
        payloads.len(),
        MAX_PAYLOAD_INSTALL_WORKERS,
        |index| payloads[index].nbytes(),
        |index| {
            let payload = &payloads[index];
            phase.detail(format!("{} ({} bytes)", payload.relative, payload.nbytes()));
            if installs[index] {
                install_directory_payload(root, payload)?;
            } else {
                verify_payload_source(payload)?;
            }
            phase.advance_bytes(payload.nbytes());
            Ok(())
        },
        |error| invalid(format!("spawn payload installer: {error}")),
        || invalid("payload installer worker panicked"),
    )?;
    for (payload, install) in payloads.iter().zip(installs) {
        if install {
            locations.push(wire::PayloadLocation {
                payload_id: payload.id.as_bytes().to_vec(),
                file: payload.relative.clone(),
                tensor: container::COMPANION_TENSOR.to_string(),
                external_repository_id: 0,
            });
        }
    }
    Ok(0)
}

/// Verify, insert and link one cache publication phase's payloads.
///
/// Up to `MAX_PAYLOAD_INSTALL_WORKERS` workers take the payloads largest first,
/// so a long payload does not start after the short ones. A reused cached weight
/// is linked without hashing. Any other payload's source is hashed; the first
/// occurrence of an identity then resolves its cache object (checking an
/// existing object, or inserting a missing one) and links it into staging, and
/// later occurrences prove only their own source bytes. A worker drops each
/// object once it is linked, so open object handles stay bounded by the worker
/// count. Locations are recorded in listed order after every payload finishes.
/// After the first error no new payload starts and that error is returned once
/// running workers finish; objects already inserted stay in the cache as
/// verified, unreferenced objects.
fn install_cache_phase_payloads(
    payloads: &[PublishPayload],
    weights: Option<&[crate::core::cache::PayloadObject]>,
    root: &crate::core::cache::Root,
    staging: &mut crate::core::cache::Staging,
    locations: &mut Vec<wire::PayloadLocation>,
    located: &mut BTreeMap<PayloadId, ()>,
    no_weights: bool,
    phase: &crate::startup::Phase,
) -> Result<u64, crate::Error> {
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU64, Ordering};

    let mut seen: std::collections::BTreeSet<_> = located.keys().copied().collect();
    let installs: Vec<_> = payloads
        .iter()
        .map(|payload| seen.insert(payload.id))
        .collect();
    let staging = Mutex::new(staging);
    let reused_bytes = AtomicU64::new(0);
    run_payload_workers(
        payloads.len(),
        MAX_PAYLOAD_INSTALL_WORKERS,
        |index| payloads[index].nbytes(),
        |index| {
            let payload = &payloads[index];
            phase.detail(format!("{} ({} bytes)", payload.relative, payload.nbytes()));
            let object = match reused_weight(payload, weights)? {
                Some(object) => {
                    reused_bytes.fetch_add(payload.nbytes(), Ordering::Relaxed);
                    installs[index].then(|| object.clone())
                }
                None => {
                    let slice = payload.source.open_slice()?;
                    verify_slice(&slice, payload.id, &payload.relative)?;
                    if installs[index] {
                        Some(resolve_cache_object_from_slice(
                            root,
                            payload,
                            &slice,
                            no_weights && is_weight(payload),
                        )?)
                    } else {
                        None
                    }
                }
            };
            if let Some(object) = object {
                staging
                    .lock()
                    .map_err(|_| invalid("cache staging lock poisoned"))?
                    .link(&object, &payload.relative)?;
            }
            phase.advance_bytes(payload.nbytes());
            Ok(())
        },
        |error| invalid(format!("spawn cache payload worker: {error}")),
        || invalid("cache payload worker panicked"),
    )?;
    for (payload, install) in payloads.iter().zip(installs) {
        if install {
            locations.push(wire::PayloadLocation {
                payload_id: payload.id.as_bytes().to_vec(),
                file: payload.relative.clone(),
                tensor: container::COMPANION_TENSOR.to_string(),
                external_repository_id: 0,
            });
            located.insert(payload.id, ());
        }
    }
    Ok(reused_bytes.into_inner())
}

fn is_weight(payload: &PublishPayload) -> bool {
    matches!(payload.role, wire::PayloadRole::Weights | wire::PayloadRole::TunedWeights)
}

/// The cache object for a payload whose source was already hashed: an existing
/// object is checked against its identity, a missing one is inserted unless the
/// export omits weights, which must already be cached.
#[cfg_attr(not(test), allow(dead_code))]
fn resolve_cache_object(
    root: &crate::core::cache::Root,
    payload: &PublishPayload,
    cached_only: bool,
) -> Result<crate::core::cache::PayloadObject, crate::Error> {
    let slice = payload.source.open_slice()?;
    resolve_cache_object_from_slice(root, payload, &slice, cached_only)
}

fn resolve_cache_object_from_slice(
    root: &crate::core::cache::Root,
    payload: &PublishPayload,
    source_slice: &Slice,
    cached_only: bool,
) -> Result<crate::core::cache::PayloadObject, crate::Error> {
    match root.payload(payload.id)? {
        Some(object) => {
            if object.length() != payload.nbytes() {
                return Err(invalid(format!(
                    "cached payload {} length differs from its declaration",
                    payload.id,
                )));
            }
            // The object name is not evidence: hash the cached bytes, unless
            // they are the very source bytes just hashed against this identity.
            if !same_bytes(object.slice(), source_slice) && object.slice().digest()? != payload.id {
                return Err(invalid(format!(
                    "cached payload {} bytes do not match their identity",
                    payload.id,
                )));
            }
            Ok(object)
        }
        None if cached_only => Err(invalid(format!(
            "no-weights export is missing cached payload {} (group {})",
            payload.id, payload.relative,
        ))),
        None => {
            let reader = SliceReader {
                slice: source_slice,
                position: 0,
            };
            let object = root.insert_payload(payload.id, payload.nbytes(), reader)?;
            if object.id() != payload.id {
                return Err(invalid("cache payload identity differs from the signed identity"));
            }
            Ok(object)
        }
    }
}

/// Whether two slices name the same bytes of the same file, so one hash covers both.
#[cfg(unix)]
fn same_bytes(left: &Slice, right: &Slice) -> bool {
    use std::os::unix::fs::MetadataExt;
    if left.offset() != right.offset() || left.len() != right.len() {
        return false;
    }
    match (left.file().metadata(), right.file().metadata()) {
        (Ok(left), Ok(right)) => left.dev() == right.dev() && left.ino() == right.ino(),
        _ => false,
    }
}

#[cfg(not(unix))]
fn same_bytes(_left: &Slice, _right: &Slice) -> bool {
    false
}

fn reused_weight<'a>(
    payload: &PublishPayload,
    weights: Option<&'a [crate::core::cache::PayloadObject]>,
) -> Result<Option<&'a crate::core::cache::PayloadObject>, crate::Error> {
    let Some(weights) = weights.filter(|_| {
        matches!(
            payload.role,
            wire::PayloadRole::Weights | wire::PayloadRole::TunedWeights
        )
    }) else {
        return Ok(None);
    };
    if !weights.iter().any(|object| object.id() == payload.id) {
        return Ok(None);
    }
    let Some(source_slice) = payload.source.as_slice() else {
        return Err(invalid(format!(
            "reused weight {} does not reference its leased cache object",
            payload.relative,
        )));
    };
    let object = weights
        .iter()
        .find(|object| {
            object.id() == payload.id
                && std::sync::Arc::ptr_eq(object.file(), source_slice.file())
                && object.slice().offset() == source_slice.offset()
                && object.length() == payload.nbytes()
        })
        .ok_or_else(|| {
            invalid(format!(
                "reused weight {} does not reference its leased cache object",
                payload.relative,
            ))
        })?;
    Ok(Some(object))
}

fn reuse_weight(
    payload: &PublishPayload,
    weights: Option<&[crate::core::cache::PayloadObject]>,
    destination: &mut Destination<'_>,
    locations: &mut Vec<wire::PayloadLocation>,
    located: bool,
) -> Result<bool, crate::Error> {
    let Some(object) = reused_weight(payload, weights)? else { return Ok(false) };
    if !located {
        let Destination::Cache(_, staging) = destination else {
            return Err(invalid("weight reuse requires the core cache"));
        };
        staging.link(object, &payload.relative)?;
        locations.push(wire::PayloadLocation {
            payload_id: payload.id.as_bytes().to_vec(),
            file: payload.relative.clone(),
            tensor: container::COMPANION_TENSOR.to_string(),
            external_repository_id: 0,
        });
    }
    Ok(true)
}

fn install_payload(
    payload: &PublishPayload,
    destination: &mut Destination<'_>,
    locations: &mut Vec<wire::PayloadLocation>,
    no_weights: bool,
) -> Result<PayloadId, crate::Error> {
    // Only stored weight bytes must already exist. Initial state, frontend
    // assets, and compressed executable resources (kernels/graphs) are installed
    // from their fresh source.
    if no_weights && matches!(
        payload.role,
        wire::PayloadRole::Weights | wire::PayloadRole::TunedWeights
    ) {
        verify_payload_source(payload)?;
        match destination {
            Destination::Cache(root, staging) => {
                let object = root.payload(payload.id)?.ok_or_else(|| {
                    invalid(format!(
                        "no-weights export is missing cached payload {} (group {})",
                        payload.id, payload.relative
                    ))
                })?;
                if object.length() != payload.nbytes() {
                    return Err(invalid(format!(
                        "cached payload {} length differs from its declaration",
                        payload.id
                    )));
                }
                // The object name is not evidence: hash the pinned cached bytes.
                let cached = object.slice().digest()?;
                if cached != payload.id {
                    return Err(invalid(format!(
                        "cached payload {} bytes do not match their identity",
                        payload.id
                    )));
                }
                // Link the leased cached object into the staged entry and
                // record its location so the published closure is complete.
                staging.link(&object, &payload.relative)?;
                locations.push(wire::PayloadLocation {
                    payload_id: payload.id.as_bytes().to_vec(),
                    file: payload.relative.clone(),
                    tensor: container::COMPANION_TENSOR.to_string(),
                    external_repository_id: 0,
                });
            }
            Destination::Directory(_) => {
                return Err(invalid(
                    "no-weights export requires the core cache, not a directory",
                ));
            }
        }
    } else {
        install_payload_bytes(payload, destination)?;
        locations.push(wire::PayloadLocation {
            payload_id: payload.id.as_bytes().to_vec(),
            file: payload.relative.clone(),
            tensor: container::COMPANION_TENSOR.to_string(),
            external_repository_id: 0,
        });
    }
    Ok(payload.id)
}

fn install_payload_bytes(
    payload: &PublishPayload,
    destination: &mut Destination<'_>,
) -> Result<(), crate::Error> {
    match destination {
        Destination::Directory(root) => install_directory_payload(root, payload)?,
        Destination::Cache(root, staging) => {
            let slice = payload.source.open_slice()?;
            verify_slice(&slice, payload.id, &payload.relative)?;
            // Reuse an already installed object instead of capturing a duplicate
            // wrapper. The caller's fresh bytes are still hashed, so a cache hit
            // never substitutes for verification of the payload being published.
            let object = match root.payload(payload.id)? {
                Some(object) => {
                    if object.length() != payload.nbytes() {
                        return Err(invalid(format!(
                            "cached payload {} length differs from its declaration",
                            payload.id
                        )));
                    }
                    // The object name is not evidence: a warm hit must also
                    // validate the cached bytes before linking them.
                    if object.slice().digest()? != payload.id {
                        return Err(invalid(format!(
                            "cached payload {} bytes do not match their identity",
                            payload.id
                        )));
                    }
                    object
                }
                None => {
                    let reader = SliceReader {
                        slice: &slice,
                        position: 0,
                    };
                    let object = root.insert_payload(payload.id, payload.nbytes(), reader)?;
                    if object.id() != payload.id {
                        return Err(invalid(
                            "cache payload identity differs from the signed identity",
                        ));
                    }
                    object
                }
            };
            staging.link(&object, &payload.relative)?;
        }
    }
    Ok(())
}

/// Install one payload into a directory core, verifying the published bytes.
fn install_directory_payload(root: &Path, payload: &PublishPayload) -> Result<(), crate::Error> {
    let path = root.join(&payload.relative);
    let slice = payload.source.open_slice()?;
    if container::link_companion(&slice, payload.id, &path, &payload.relative)? {
        return Ok(());
    }
    verify_slice(&slice, payload.id, &payload.relative)?;
    write_verified_companion(root, &payload.relative, payload.id, &slice)
}

/// Stream one payload into its companion wrapper, then verify the bytes that
/// were actually written against the signed identity. No raw temporary copy is
/// created: the source is read once and the written companion is hashed.
fn write_verified_companion(
    directory: &Path,
    relative: &str,
    id: PayloadId,
    source: &Slice,
) -> Result<(), crate::Error> {
    let nbytes = source.len();
    let path = directory.join(relative);
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| io("create payload directory", e))?;
    }
    let mut input = SliceReader {
        slice: source,
        position: 0,
    };
    let mut output = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&path)
        .map_err(|e| io("create companion", e))?;
    let mut consumed = 0u64;
    let result = (|| -> Result<(), crate::Error> {
        {
            let reader = &mut input;
            let consumed = &mut consumed;
            let mut writer = ContainerWriter::new(&mut output, container::PAYLOAD_FORMAT)?;
            writer.add(
                container::COMPANION_TENSOR,
                nbytes,
                Source::Reader(Box::new(move |offset: u64, buffer: &mut [u8]| {
                    if offset != *consumed {
                        return Err(invalid("payload read is not sequential"));
                    }
                    reader
                        .read_exact(buffer)
                        .map_err(|e| io("read payload", e))?;
                    *consumed += buffer.len() as u64;
                    Ok(())
                })),
            )?;
            writer.finish()?;
        }
        output.sync_all().map_err(|e| io("sync companion", e))?;
        if consumed != nbytes {
            return Err(invalid("companion length disagrees with the signed length"));
        }
        // Hash what was published, not what we believe we read.
        let file = File::open(&path).map_err(|e| io("open companion", e))?;
        let slice = Slice::new(std::sync::Arc::new(file), container_base(&path)?, nbytes)?;
        if slice.digest()? != id {
            return Err(invalid("payload bytes do not match their identity"));
        }
        Ok(())
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(&path);
    }
    result
}

/// Byte offset of the companion payload inside its wrapper.
fn container_base(path: &Path) -> Result<u64, crate::Error> {
    let container = container::Container::open(path)?;
    Ok(container.tensor(container::COMPANION_TENSOR)?.offset())
}

struct HashingWriter<'a, W: Write> {
    inner: &'a mut W,
    hasher: &'a mut Sha256,
}

impl<W: Write> Write for HashingWriter<'_, W> {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        // Hash exactly what the sink accepted, so a short write never hashes
        // unwritten bytes and a retry never hashes the same bytes twice.
        let written = self.inner.write(bytes)?;
        self.hasher.update(&bytes[..written]);
        Ok(written)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush()
    }
}

/// Minimal streaming SHA-256 so payload identity is computed over payload bytes.
struct Sha256 {
    context: ring::digest::Context,
}

impl Sha256 {
    fn new() -> Self {
        Self {
            context: ring::digest::Context::new(&ring::digest::SHA256),
        }
    }

    fn update(&mut self, bytes: &[u8]) {
        self.context.update(bytes);
    }

    fn finish(self) -> [u8; 32] {
        let mut hash = [0u8; 32];
        hash.copy_from_slice(self.context.finish().as_ref());
        hash
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(name: &str) -> PathBuf {
        static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let unique = COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "flare-export-{}-{unique}-{name}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).unwrap();
        path
    }

    #[test]
    fn metadata_preflight_rejects_before_opening_sources_or_staging() {
        use wire::ExecutableKind::{Cubin, Graph};
        let root = scratch("metadata-preflight");
        let key = ring::signature::Ed25519KeyPair::from_seed_unchecked(&[3; 32]).unwrap();
        let resource = |kind, nbytes| PublishResource {
            kind, nbytes, path: root.join("absent-executable"),
        };
        let rank = |rank, decoded_nbytes| PublishRank {
            body: wire::RankBody {
                rank, deployment_id: "device".into(),
                compressed_prepared_weights: Some(wire::CompressedPreparedWeightCatalog {
                    decoded_nbytes, zstd: vec![1],
                }),
                ..Default::default()
            },
            payloads: vec![], resources: vec![resource(Cubin, 32)],
        };
        let mut request = PublishRequest {
            core: Default::default(), core_id: [1; 32], public_key: [2; 32],
            accepted: "example".into(), no_weights: false,
            payloads: vec![PublishPayload::from_path(wire::PayloadRole::Weights, "",
                root.join("absent-frontend"), 0, 1, PayloadId::of(b"x"), Some("frontend.tokenizer".into()))],
            deployments: vec![PublishDeployment {
                body: wire::DeploymentBody { deployment_id: "device".into(), ..Default::default() },
                payloads: vec![], ranks: (0..9).map(|i| rank(i, 120 << 20)).collect(),
            }],
        };
        let reject = |request: &PublishRequest, expected: &str| {
            let err = publish(request, &key, Destination::Directory(&root)).unwrap_err();
            assert!(err.to_string().contains(expected), "{err}");
            assert_eq!(std::fs::read_dir(&root).unwrap().count(), 0);
        };
        reject(&request, "deployment device reconstructed rank metadata through rank 8");
        request.deployments[0].ranks = vec![rank(0, schema::MAX_BODY as u64)];
        reject(&request, "reconstructed rank body exceeds its limit");
        request.deployments[0].ranks[0].body.compressed_prepared_weights = None;
        request.deployments[0].ranks[0].resources = vec![resource(Graph, 1), resource(Cubin, 1)];
        reject(&request, "cubins before graphs");
        for nbytes in [0, (4 << 40) + 1] {
            request.deployments[0].ranks[0].resources = vec![resource(Cubin, nbytes)];
            reject(&request, "invalid executable decoded length");
        }
        request.deployments[0].ranks[0].resources = vec![resource(Cubin, 4 << 40), resource(Graph, 1)];
        metadata::preflight(&request, &request.core).unwrap();
        std::fs::remove_dir(root).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn same_bytes_requires_the_same_file_span() {
        use crate::core::cache::Root;

        let work = scratch("same-bytes");
        let bytes: Vec<u8> = (0..8192u32).map(|index| (index % 251) as u8).collect();
        let path = work.join("source.bin");
        let copy = work.join("copy.bin");
        std::fs::write(&path, &bytes).unwrap();
        std::fs::write(&copy, &bytes).unwrap();
        let open = |path: &Path| std::sync::Arc::new(File::open(path).unwrap());
        let span = Slice::new(open(&path), 0, 4096).unwrap();
        // Another descriptor of the same file names the same bytes; equal bytes elsewhere do not.
        assert!(same_bytes(&span, &Slice::new(open(&path), 0, 4096).unwrap()));
        assert!(!same_bytes(&span, &Slice::new(open(&copy), 0, 4096).unwrap()));
        assert!(!same_bytes(&span, &Slice::new(open(&path), 4096, 4096).unwrap()));
        assert!(!same_bytes(&span, &Slice::new(open(&path), 0, 8192).unwrap()));

        // A payload whose source is the cache object's own span resolves to that object.
        let cache = work.join("cache");
        std::fs::create_dir_all(&cache).unwrap();
        let root = Root::open(&cache).unwrap();
        let id = PayloadId::of(&bytes);
        let object = root.capture_payload(bytes.len() as u64, bytes.as_slice()).unwrap();
        let payload = PublishPayload {
            role: wire::PayloadRole::Weights,
            relative: "deployments/sm120-tp1/shared/table.safetensors".into(),
            source: object.slice().clone().into(),
            id,
            tensor: None,
        };
        assert!(same_bytes(
            root.payload(id).unwrap().unwrap().slice(),
            payload.source.as_slice().unwrap()
        ));
        let (resolved, read) = container::count_payload_reads(&[object.path().to_path_buf()], || {
            resolve_cache_object(&root, &payload, false)
        });
        assert_eq!(resolved.unwrap().id(), id);
        assert_eq!(read, 0, "the object is the source span already hashed");
    }

    fn write_source(directory: &Path, name: &str, bytes: &[u8]) -> CapturedSource {
        let path = directory.join(name);
        std::fs::write(&path, bytes).unwrap();
        CapturedSource {
            offset: 0,
            path,
            file_offset: 0,
            nbytes: bytes.len() as u64,
        }
    }

    fn group(relative: &str, spans: Vec<CapturedSpan>) -> CapturedGroup {
        CapturedGroup {
            name: relative.to_string(),
            role: 0,
            relative: relative.to_string(),
            spans,
        }
    }

    #[test]
    fn assembly_hashes_exact_payload_bytes_and_maps_initializers() {
        let source = scratch("a-source");
        let output = scratch("a-output");
        let bytes = b"0123456789abcdef".to_vec();
        let source = write_source(&source, "storage.bin", &bytes);
        let ranks = vec![CapturedRank {
            rank: 0,
            groups: vec![group(
                "weights/layer-000.safetensors",
                vec![
                    CapturedSpan {
                        allocation: "device-0".into(),
                        destination_offset: 0x1000,
                        source_offset: 0,
                        nbytes: 4,
                    },
                    CapturedSpan {
                        allocation: "device-0".into(),
                        destination_offset: 0x1100,
                        source_offset: 8,
                        nbytes: 8,
                    },
                ],
            )],
            sources: vec![source],
        }];
        let assembled = assemble(&output, &ranks).unwrap();
        let payload = &assembled[0].payloads[0];
        let expected = PayloadId::of(b"012389abcdef");
        assert_eq!(payload.id, expected);
        assert_eq!(payload.length, 12);
        let container = container::Container::open(&payload.path).unwrap();
        let stored = container.tensor(container::COMPANION_TENSOR).unwrap();
        assert_eq!(stored.len(), 12);
        let mut raw = Vec::new();
        stored.copy_to(&mut raw).unwrap();
        assert_eq!(raw, b"012389abcdef".to_vec());
        assert_eq!(
            assembled[0].initializers,
            vec![
                AssembledInitializer {
                    allocation: "device-0".into(),
                    destination_offset: 0x1000,
                    payload: expected,
                    payload_offset: 0,
                    nbytes: 4,
                },
                AssembledInitializer {
                    allocation: "device-0".into(),
                    destination_offset: 0x1100,
                    payload: expected,
                    payload_offset: 4,
                    nbytes: 8,
                },
            ]
        );
    }

    #[test]
    fn uncovered_source_ranges_are_rejected() {
        let source = scratch("a-source");
        let output = scratch("a-output");
        let part = write_source(&source, "storage.bin", b"abcd");
        let ranks = vec![CapturedRank {
            rank: 0,
            groups: vec![group(
                "weights/layer-000.safetensors",
                vec![CapturedSpan {
                    allocation: "device-0".into(),
                    destination_offset: 0,
                    source_offset: 1,
                    nbytes: 8,
                }],
            )],
            sources: vec![part],
        }];
        assert!(assemble(&output, &ranks).is_err());
    }

    struct OneByteWriter(Vec<u8>);

    impl Write for OneByteWriter {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            if bytes.is_empty() {
                return Ok(0);
            }
            self.0.push(bytes[0]);
            Ok(1)
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn hashing_writer_hashes_each_written_byte_exactly_once() {
        let content = b"payload bytes that are written one at a time";
        let mut hasher = Sha256::new();
        let mut sink = OneByteWriter(Vec::new());
        {
            let mut writer = HashingWriter {
                inner: &mut sink,
                hasher: &mut hasher,
            };
            // A single call must not hash the whole buffer if the sink accepts
            // one byte; the retry loop then hashes each accepted byte once.
            writer.write_all(content).unwrap();
        }
        assert_eq!(sink.0, content);
        let expected = PayloadId::of(content);
        assert_eq!(PayloadId::from_bytes(hasher.finish()), expected);
    }

    fn initializer(
        allocation: &str,
        destination_offset: u64,
        payload: &[u8],
        source_offset: u64,
        nbytes: u64,
        role: wire::PayloadRole,
    ) -> wire::Initializer {
        wire::Initializer {
            allocation: allocation.into(),
            destination_offset,
            source: Some(wire::PayloadUse {
                slice: Some(wire::PayloadSlice {
                    payload_id: payload.to_vec(),
                    offset: source_offset,
                    nbytes,
                }),
                role: role as i32,
            }),
        }
    }

    #[test]
    fn initializer_coalescing_merges_only_exact_adjacent_runs() {
        let bytes = b"payload";
        let mut initializers = vec![
            initializer("device-0", 0, bytes, 0, 4, wire::PayloadRole::Weights),
            initializer("device-0", 4, bytes, 4, 4, wire::PayloadRole::Weights),
            initializer("device-0", 9, bytes, 8, 4, wire::PayloadRole::Weights),
            initializer("device-0", 13, bytes, 20, 4, wire::PayloadRole::Weights),
            initializer("device-0", 17, b"other", 24, 4, wire::PayloadRole::Weights),
            initializer("device-1", 0, bytes, 0, 4, wire::PayloadRole::Weights),
            initializer("device-0", 21, bytes, 28, 4, wire::PayloadRole::TunedWeights),
        ];
        coalesce_initializers(&mut initializers).unwrap();
        assert_eq!(initializers.len(), 6);
        assert_eq!(
            (
                initializers[0].destination_offset,
                initializers[0].source.as_ref().unwrap().slice.as_ref().unwrap().offset,
                initializers[0].source.as_ref().unwrap().slice.as_ref().unwrap().nbytes,
            ),
            (0, 0, 8)
        );
        assert_eq!(initializers[1].destination_offset, 9);
        assert_eq!(initializers[2].destination_offset, 13);
        assert_eq!(initializers[3].destination_offset, 17);
        assert_eq!(
            initializers[3].source.as_ref().unwrap().slice.as_ref().unwrap().payload_id,
            b"other"
        );
        assert_eq!(initializers[4].allocation, "device-1");
        assert_eq!(initializers[5].destination_offset, 21);
    }

    #[test]
    fn initializer_coalescing_keeps_role_boundary_without_other_differences() {
        let payload = b"payload";
        let mut initializers = vec![
            initializer("device-0", 0, payload, 0, 4, wire::PayloadRole::Weights),
            initializer("device-0", 4, payload, 4, 4, wire::PayloadRole::TunedWeights),
        ];
        coalesce_initializers(&mut initializers).unwrap();
        assert_eq!(initializers.len(), 2);
        assert_eq!(initializers[0].source.as_ref().unwrap().slice.as_ref().unwrap().nbytes, 4);
        assert_eq!(initializers[1].destination_offset, 4);
        assert_eq!(initializers[1].source.as_ref().unwrap().role, wire::PayloadRole::TunedWeights as i32);
    }

    #[test]
    fn initializer_coalescing_keeps_payload_id_boundary_without_other_differences() {
        let first = b"first";
        let second = b"other";
        let mut initializers = vec![
            initializer("device-0", 0, first, 0, 4, wire::PayloadRole::Weights),
            initializer("device-0", 4, second, 4, 4, wire::PayloadRole::Weights),
        ];
        coalesce_initializers(&mut initializers).unwrap();
        assert_eq!(initializers.len(), 2);
        assert_eq!(initializers[0].source.as_ref().unwrap().slice.as_ref().unwrap().nbytes, 4);
        assert_eq!(initializers[1].destination_offset, 4);
        assert_eq!(initializers[1].source.as_ref().unwrap().slice.as_ref().unwrap().offset, 4);
    }

    #[test]
    fn staged_directory_publication_preserves_occupied_destinations() {
        let root = scratch("staged-directory");
        let stage = root.join("stage");
        std::fs::create_dir_all(stage.join("weights")).unwrap();
        std::fs::write(stage.join("model.safetensors"), b"primary").unwrap();
        std::fs::write(stage.join("weights/layer-000.safetensors"), b"weights").unwrap();
        let occupied = root.join("occupied");
        std::fs::create_dir(&occupied).unwrap();
        std::fs::write(occupied.join("user-file"), b"keep").unwrap();
        assert!(publish_staged_directory(&stage, &occupied).is_err());
        assert_eq!(std::fs::read(occupied.join("user-file")).unwrap(), b"keep");
        assert!(!occupied.join("model.safetensors").exists());
        assert!(stage.join("model.safetensors").is_file());

        let destination = root.join("export/core");
        publish_staged_directory(&stage, &destination).unwrap();
        assert!(!stage.exists());
        assert_eq!(
            std::fs::read(destination.join("model.safetensors")).unwrap(),
            b"primary"
        );
        assert_eq!(
            std::fs::read(destination.join("weights/layer-000.safetensors")).unwrap(),
            b"weights"
        );
        std::fs::remove_dir_all(root).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn staged_directory_rejects_symlinks_before_publication() {
        let root = scratch("staged-symlink");
        let stage = root.join("stage");
        std::fs::create_dir(&stage).unwrap();
        std::fs::write(root.join("user-file"), b"keep").unwrap();
        std::os::unix::fs::symlink(root.join("user-file"), stage.join("model.safetensors"))
            .unwrap();
        let destination = root.join("core");
        assert!(publish_staged_directory(&stage, &destination).is_err());
        assert!(!destination.exists());
        assert_eq!(std::fs::read(root.join("user-file")).unwrap(), b"keep");
        std::fs::remove_dir_all(root).unwrap();
    }

    fn corrupt_cached_payload(root: &crate::core::cache::Root, id: PayloadId) {
        let object = root.payload(id).unwrap().unwrap();
        let path = object.path().to_path_buf();
        let offset = object.slice().offset();
        drop(object);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600)).unwrap();
        }
        #[cfg(windows)]
        {
            let mut permissions = std::fs::metadata(&path).unwrap().permissions();
            permissions.set_readonly(false);
            std::fs::set_permissions(&path, permissions).unwrap();
        }
        use std::io::{Seek, SeekFrom, Write};
        let mut file = OpenOptions::new().write(true).open(&path).unwrap();
        file.seek(SeekFrom::Start(offset + 1)).unwrap();
        file.write_all(&[0x5a]).unwrap();
        file.sync_all().unwrap();
    }

    #[test]
    fn warm_hits_reject_corrupted_cached_bytes_with_a_valid_header() {
        use crate::core::cache::Root;
        let root_dir = scratch("corrupt-hit");
        let cache = root_dir.join("cache");
        std::fs::create_dir_all(&cache).unwrap();
        let root = Root::open(&cache).unwrap();
        let bytes = b"prepared weight bytes".to_vec();
        let id = PayloadId::of(&bytes);
        let path = root_dir.join("weight.bin");
        std::fs::write(&path, &bytes).unwrap();
        root.capture_payload(bytes.len() as u64, bytes.as_slice()).unwrap();
        corrupt_cached_payload(&root, id);
        let payload = PublishPayload {
            role: wire::PayloadRole::Weights,
            relative: "weights/weight.safetensors".into(),
            source: pin_file(&path, bytes.len() as u64).unwrap().into(),
            id,
            tensor: None,
        };
        // Normal export reuses the object; the corrupted cached bytes must fail.
        let mut staging = root.stage("model", "entry-normal").unwrap();
        let error = install_payload_bytes(&payload, &mut Destination::Cache(&root, &mut staging))
            .unwrap_err();
        assert!(error.to_string().contains("cached payload"), "{error}");

        // --no-weights initial state with the same identity must also reject it.
        let state_root_dir = scratch("corrupt-state");
        let state_cache = state_root_dir.join("cache");
        std::fs::create_dir_all(&state_cache).unwrap();
        let state_root = Root::open(&state_cache).unwrap();
        let state = b"initial state bytes".to_vec();
        let state_id = PayloadId::of(&state);
        let state_path = state_root_dir.join("state.bin");
        std::fs::write(&state_path, &state).unwrap();
        state_root
            .capture_payload(state.len() as u64, state.as_slice())
            .unwrap();
        corrupt_cached_payload(&state_root, state_id);
        let state_payload = PublishPayload {
            role: wire::PayloadRole::InitialState,
            relative: "state/initial.safetensors".into(),
            source: pin_file(&state_path, state.len() as u64).unwrap().into(),
            id: state_id,
            tensor: None,
        };
        let mut staging = state_root.stage("model", "entry-state").unwrap();
        let error = install_payload_bytes(
            &state_payload,
            &mut Destination::Cache(&state_root, &mut staging),
        )
        .unwrap_err();
        assert!(error.to_string().contains("cached payload"), "{error}");
        let _ = std::fs::remove_dir_all(&root_dir);
        let _ = std::fs::remove_dir_all(&state_root_dir);
    }

    #[test]
    fn warm_hits_reject_corrupted_source_bytes_before_reuse() {
        use crate::core::cache::Root;
        let root_dir = scratch("corrupt-source");
        let cache = root_dir.join("cache");
        std::fs::create_dir_all(&cache).unwrap();
        let root = Root::open(&cache).unwrap();
        let bytes = b"prepared weight bytes".to_vec();
        let id = PayloadId::of(&bytes);
        let path = root_dir.join("weight.bin");
        std::fs::write(&path, &bytes).unwrap();
        root.capture_payload(bytes.len() as u64, bytes.as_slice()).unwrap();
        let source = pin_file(&path, bytes.len() as u64).unwrap();
        std::fs::write(&path, vec![0x5a; bytes.len()]).unwrap();
        let payload = PublishPayload {
            role: wire::PayloadRole::Weights,
            relative: "weights/weight.safetensors".into(),
            source: source.into(),
            id,
            tensor: None,
        };
        let mut staging = root.stage("model", "source-normal").unwrap();
        let error = install_payload_bytes(&payload, &mut Destination::Cache(&root, &mut staging))
            .unwrap_err();
        assert!(error.to_string().contains("bytes do not match the assigned identity"), "{error}");

        let mut locations = Vec::new();
        let mut staging = root.stage("model", "source-no-weights").unwrap();
        let error = install_payload(
            &payload,
            &mut Destination::Cache(&root, &mut staging),
            &mut locations,
            true,
        )
        .unwrap_err();
        assert!(error.to_string().contains("bytes do not match the assigned identity"), "{error}");
        assert!(locations.is_empty(), "rejected source recorded a staged location");
        assert_eq!(
            std::fs::read_dir(staging.directory()).unwrap().count(),
            0,
            "rejected no-weights source left staged files"
        );
        assert!(
            root.versions("model").unwrap_or_default().is_empty(),
            "rejected no-weights source published an entry"
        );
        assert_eq!(
            root.payload(id).unwrap().unwrap().slice().digest().unwrap(),
            id,
            "the valid cached object was mutated or accepted as source evidence"
        );
        let _ = std::fs::remove_dir_all(root_dir);
    }

    #[test]
    fn install_payload_bytes_rechecks_reopened_file_slice() {
        let root = scratch("path-recheck");
        let path = root.join("kernels.plain");
        let bytes = b"sealed executable bytes".to_vec();
        let id = PayloadId::of(&bytes);
        std::fs::write(&path, vec![0x5a; bytes.len()]).unwrap();
        let destination = root.join("core");
        let mut destination = Destination::Directory(&destination);
        let payload = PublishPayload {
            role: wire::PayloadRole::Kernels,
            relative: "deployments/sm120-tp1/rank-0/kernels.safetensors".to_string(),
            source: PayloadSource::from_file(&path, bytes.len() as u64),
            id,
            tensor: None,
        };
        let error = install_payload_bytes(&payload, &mut destination).unwrap_err();
        assert!(error.to_string().contains("bytes do not match the assigned identity"), "{error}");
        assert!(!root.join("core").exists());
        let _ = std::fs::remove_dir_all(root);
    }

    fn write_wrapper(path: &Path, bytes: &[u8]) {
        let mut file = File::create(path).unwrap();
        let mut writer = ContainerWriter::new(&mut file, container::PAYLOAD_FORMAT).unwrap();
        writer
            .add(container::COMPANION_TENSOR, bytes.len() as u64, Source::Bytes(bytes.to_vec()))
            .unwrap();
        writer.finish().unwrap();
    }

    fn wrapped_payload(path: &Path, id: PayloadId) -> PublishPayload {
        let file = std::sync::Arc::new(File::open(path).unwrap());
        PublishPayload {
            role: wire::PayloadRole::Weights,
            relative: "weights/tp1/rank-0/layer-000.safetensors".into(),
            source: container::Container::open_pinned(file)
                .unwrap()
                .tensor(container::COMPANION_TENSOR)
                .unwrap()
                .into(),
            id,
            tensor: None,
        }
    }

    #[test]
    fn companion_prefix_matches_the_written_wrapper() {
        let root = scratch("companion-prefix");
        let bytes: Vec<u8> = (0..=255).cycle().take(10_000).collect();
        let path = root.join("wrapper.safetensors");
        write_wrapper(&path, &bytes);
        let written = std::fs::read(&path).unwrap();
        let prefix = container::companion_prefix(bytes.len() as u64).unwrap();
        assert_eq!(written.len(), prefix.len() + bytes.len());
        assert_eq!(&written[..prefix.len()], prefix.as_slice());
        assert_eq!(&written[prefix.len()..], bytes.as_slice());
        let _ = std::fs::remove_dir_all(root);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn directory_installation_links_a_wrapped_source_and_hashes_it_once() {
        use std::os::unix::fs::MetadataExt;
        let root = scratch("link-wrapped");
        let bytes: Vec<u8> = (0..=255).cycle().take(3 << 20).collect();
        let id = PayloadId::of(&bytes);
        let source_path = root.join("source.safetensors");
        write_wrapper(&source_path, &bytes);
        let payload = wrapped_payload(&source_path, id);
        let core = root.join("core");
        let (result, read) = container::count_payload_reads(std::slice::from_ref(&source_path), || {
            install_payload_bytes(&payload, &mut Destination::Directory(&core))
        });
        result.unwrap();
        assert_eq!(read, bytes.len() as u64, "the linked payload must be hashed exactly once");
        let source = std::fs::metadata(&source_path).unwrap();
        let published = std::fs::metadata(core.join(&payload.relative)).unwrap();
        assert_eq!((published.dev(), published.ino()), (source.dev(), source.ino()));
        assert_eq!(published.nlink(), 2);
        let _ = std::fs::remove_dir_all(root);
    }

    #[cfg(unix)]
    #[test]
    fn directory_installation_copies_an_unwrapped_source() {
        use std::os::unix::fs::MetadataExt;
        let root = scratch("copy-unwrapped");
        let bytes = b"raw payload bytes".to_vec();
        let id = PayloadId::of(&bytes);
        let source_path = root.join("raw.bin");
        std::fs::write(&source_path, &bytes).unwrap();
        let payload = PublishPayload {
            role: wire::PayloadRole::Weights,
            relative: "weights/raw.safetensors".into(),
            source: pin_file(&source_path, bytes.len() as u64).unwrap().into(),
            id,
            tensor: None,
        };
        let core = root.join("core");
        install_payload_bytes(&payload, &mut Destination::Directory(&core)).unwrap();
        let published_path = core.join(&payload.relative);
        let source = std::fs::metadata(&source_path).unwrap();
        let published = std::fs::metadata(&published_path).unwrap();
        assert_ne!(published.ino(), source.ino());
        let slice = container::Container::open(&published_path)
            .unwrap()
            .tensor(container::COMPANION_TENSOR)
            .unwrap();
        assert_eq!(slice.digest().unwrap(), id);
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn directory_installation_rejects_a_corrupt_wrapped_source() {
        let root = scratch("link-corrupt");
        let bytes = b"signed wrapped payload".to_vec();
        let id = PayloadId::of(&bytes);
        let source_path = root.join("source.safetensors");
        write_wrapper(&source_path, &vec![0x5a; bytes.len()]);
        let payload = wrapped_payload(&source_path, id);
        let core = root.join("core");
        let error = install_payload_bytes(&payload, &mut Destination::Directory(&core))
            .unwrap_err();
        assert!(error.to_string().contains("bytes do not match the assigned identity"), "{error}");
        assert!(!core.join(&payload.relative).exists());
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn duplicate_deployment_payload_occurrence_is_still_source_checked() {
        use crate::core::cache::Root;
        let root_dir = scratch("duplicate-deployment");
        let cache = root_dir.join("cache");
        std::fs::create_dir_all(&cache).unwrap();
        let root = Root::open(&cache).unwrap();
        let bytes = b"same payload".to_vec();
        let corrupt = vec![0x5a; bytes.len()];
        let id = PayloadId::of(&bytes);
        let valid_path = root_dir.join("valid.bin");
        let corrupt_path = root_dir.join("corrupt.bin");
        std::fs::write(&valid_path, &bytes).unwrap();
        std::fs::write(&corrupt_path, &corrupt).unwrap();
        let graph_path = root_dir.join("graph.bin");
        std::fs::write(&graph_path, b"graph").unwrap();
        let payload = |relative: &str, path: &Path| PublishPayload {
            role: wire::PayloadRole::Weights,
            relative: relative.into(),
            source: pin_file(path, bytes.len() as u64).unwrap().into(),
            id,
            tensor: None,
        };
        let request = PublishRequest {
            core: wire::CoreBody {
                format_version: schema::FORMAT_VERSION,
                core_id: vec![1; 32],
                model_identity: "model".into(),
                hardware_identity: "sm120".into(),
                publisher: None,
                frontend: None,
                sampling_defaults: None,
                payloads: vec![],
                assets: vec![],
                deployments: vec![],
                adapter: None,
            },
            payloads: vec![],
            deployments: vec![PublishDeployment {
                body: wire::DeploymentBody {
                    deployment_id: "sm120-tp1".into(),
                    architecture: vec![12, 0],
                    tensor_parallel: 1,
                    contract: None,
                    ..Default::default()
                },
                ranks: vec![PublishRank {
                    body: wire::RankBody {
                        rank: 0,
                        deployment_id: "sm120-tp1".into(),
                        context: Some(crate::runtime_core::wire::Context::default()),
                        allocations: vec![wire::Allocation {
                            name: "device-0".into(),
                            nbytes: 1,
                            alignment: 1,
                            address: Some(0x1000),
                            memory: 0,
                            sizing: None,
                            relocations: vec![],
                        }],
                        graphs: vec![wire::Graph {
                            name: "decode".into(),
                            flags: 0,
                            resource: 0,
                            node_count: 1,
                            edge_count: 0,
                            functions: vec![],
                            min_compute_sms: 0,
                            max_cluster_size: 0,
                            allocations: vec![],
                        }],
                        ..Default::default()
                    },
                    payloads: vec![],
                    resources: vec![PublishResource {
                        kind: wire::ExecutableKind::Graph,
                        path: graph_path,
                        nbytes: 5,
                    }],
                }],
                payloads: vec![
                    payload("deployments/sm120-tp1/weights/one.safetensors", &valid_path),
                    payload("deployments/sm120-tp1/weights/two.safetensors", &corrupt_path),
                ],
            }],
            core_id: [1; 32],
            public_key: [2; 32],
            accepted: "example".into(),
            no_weights: false,
        };
        let key = ring::signature::Ed25519KeyPair::from_pkcs8(
            ring::signature::Ed25519KeyPair::generate_pkcs8(&ring::rand::SystemRandom::new())
                .unwrap()
                .as_ref(),
        )
        .unwrap();
        let mut staging = root.stage("model", "duplicate-deployment").unwrap();
        let error = publish(&request, &key, Destination::Cache(&root, &mut staging)).unwrap_err();
        assert!(error.to_string().contains("bytes do not match the assigned identity"), "{error}");
        // Concurrent directory installation still proves the duplicate's own bytes.
        let directory = root_dir.join("directory");
        std::fs::create_dir_all(&directory).unwrap();
        let error = publish(&request, &key, Destination::Directory(&directory)).unwrap_err();
        assert!(error.to_string().contains("bytes do not match the assigned identity"), "{error}");
        let _ = std::fs::remove_dir_all(root_dir);
    }

    #[test]
    fn no_weights_requires_only_weight_roles() {
        use crate::core::cache::Root;
        let root_dir = scratch("noweights-roles");
        let cache = root_dir.join("cache");
        std::fs::create_dir_all(&cache).unwrap();
        let root = Root::open(&cache).unwrap();
        let weight_bytes = b"prepared weight".to_vec();
        let weight_id = PayloadId::of(&weight_bytes);
        let weight_path = root_dir.join("weight.bin");
        std::fs::write(&weight_path, &weight_bytes).unwrap();
        root.capture_payload(weight_bytes.len() as u64, weight_bytes.as_slice())
            .unwrap();
        let state_bytes = b"new initial state".to_vec();
        let state_id = PayloadId::of(&state_bytes);
        let state_path = root_dir.join("state.bin");
        std::fs::write(&state_path, &state_bytes).unwrap();
        let kernel_bytes = b"compressed kernel".to_vec();
        let kernel_path = root_dir.join("kernel.bin");
        std::fs::write(&kernel_path, &kernel_bytes).unwrap();
        let graph_bytes = b"compressed graph".to_vec();
        let graph_path = root_dir.join("graph.bin");
        std::fs::write(&graph_path, &graph_bytes).unwrap();
        let payload = |role, path: &std::path::PathBuf, id, bytes: &[u8]| PublishPayload {
            role,
            relative: format!("weights/{}", path.file_name().unwrap().to_string_lossy()),
            source: pin_file(path, bytes.len() as u64).unwrap().into(),
            id,
            tensor: None,
        };
        let _key = ring::signature::Ed25519KeyPair::from_pkcs8(
            ring::signature::Ed25519KeyPair::generate_pkcs8(&ring::rand::SystemRandom::new())
                .unwrap()
                .as_ref(),
        )
        .unwrap();
        let core_id = [7u8; 32];
        use ring::signature::KeyPair;
        let key = ring::signature::Ed25519KeyPair::from_pkcs8(
            ring::signature::Ed25519KeyPair::generate_pkcs8(&ring::rand::SystemRandom::new())
                .unwrap()
                .as_ref(),
        )
        .unwrap();
        let public_key: [u8; 32] = key.public_key().as_ref().try_into().unwrap();
        let request = PublishRequest {
            core: wire::CoreBody {
                format_version: schema::FORMAT_VERSION,
                core_id: core_id.to_vec(),
                model_identity: "model".into(),
                hardware_identity: "gb202".into(),
                publisher: Some(wire::PublisherMetadata {
                    namespace: "example".into(),
                    official_source: "https://huggingface.co/example/model".into(),
                    development: false,
                    license_name: String::new(),
                    license_link: String::new(),
                    ranks: 0,
                }),
                frontend: Some(crate::runtime_core::wire::FrontendSettings::default()),
                sampling_defaults: Some(
                    crate::runtime_core::wire::DefaultSamplingParameters::default(),
                ),
                payloads: vec![],
                assets: vec![],
                deployments: vec![],
                adapter: None,
            },
            payloads: vec![],
            deployments: vec![PublishDeployment {
                body: wire::DeploymentBody {
                    deployment_id: "gb202-tp1".into(),
                    architecture: vec![12, 0],
                    tensor_parallel: 1,
                    contract: Some(crate::runtime_core::wire::ServingContract::default()),
                    ..Default::default()
                },
                ranks: vec![PublishRank {
                    body: wire::RankBody {
                        rank: 0,
                        deployment_id: "gb202-tp1".into(),
                        context: Some(crate::runtime_core::wire::Context::default()),
                        modules: vec![wire::Module {
                            name: "kernel".into(),
                            cubin: 0,
                            globals: vec![],
                        }],
                        functions: vec![wire::Function {
                            module: "kernel".into(),
                            symbol: "decode".into(),
                            parameter_sizes: vec![],
                            attributes: vec![],
                        }],
                        graphs: vec![wire::Graph {
                            name: "decode".into(),
                            flags: 0,
                            resource: 1,
                            node_count: 1,
                            edge_count: 0,
                            functions: vec![0],
                            min_compute_sms: 0,
                            max_cluster_size: 0,
                            allocations: vec![],
                        }],
                        allocations: vec![wire::Allocation {
                            name: "device-0".into(),
                            nbytes: weight_bytes.len() as u64,
                            alignment: 256,
                            address: Some(0x1000),
                            memory: 0,
                            sizing: None,
                            relocations: vec![],
                        }],
                        ..Default::default()
                    },
                    payloads: vec![
                        payload(wire::PayloadRole::Weights, &weight_path, weight_id, &weight_bytes),
                        payload(wire::PayloadRole::InitialState, &state_path, state_id, &state_bytes),
                    ],
                    resources: vec![
                        PublishResource {
                            kind: wire::ExecutableKind::Cubin,
                            path: kernel_path,
                            nbytes: kernel_bytes.len() as u64,
                        },
                        PublishResource {
                            kind: wire::ExecutableKind::Graph,
                            path: graph_path,
                            nbytes: graph_bytes.len() as u64,
                        },
                    ],
                }],
                payloads: vec![],
            }],
            core_id,
            public_key,
            accepted: "example".into(),
            no_weights: true,
        };
        // A deployment with no graphs/executable resources is rejected only by
        // deployment validation, so this exercises role gating first: fresh
        // state and kernel payloads are accepted, cached weights are required.
        let entry = "gb202-tp1-000000000000";
        let mut staging = root.stage("model", entry).unwrap();
        let result = publish(&request, &key, Destination::Cache(&root, &mut staging));
        match result {
            Ok(_) => {
                // Fresh objects were written; cached weight reused.
                assert!(root.payload(state_id).unwrap().is_some());
                assert!(root.payload(weight_id).unwrap().is_some());
            }
            Err(error) => panic!("fresh state/executable payloads must not require cache: {error}"),
        }
        let object = root.payload(weight_id).unwrap().unwrap();
        let mut request = request;
        let weight = request.deployments[0].ranks[0].payloads.iter_mut()
            .find(|payload| payload.role == wire::PayloadRole::Weights).unwrap();
        let live_source = weight.source.clone();
        weight.source = object.slice().clone().into();
        let mut fast = root.stage("model", "reuse").unwrap();
        publish_reusing_cached_weights(&request, &key, Destination::Cache(&root, &mut fast), &[object.clone()]).unwrap();

        request.deployments[0].ranks[0].payloads.iter_mut()
            .find(|payload| payload.role == wire::PayloadRole::Weights).unwrap().source = live_source;
        let mut unpinned = root.stage("model", "unpinned").unwrap();
        let error = publish_reusing_cached_weights(&request, &key, Destination::Cache(&root, &mut unpinned), &[object.clone()]).unwrap_err();
        assert!(error.to_string().contains("leased cache object"), "{error}");

        request.deployments[0].ranks[0].payloads.iter_mut()
            .find(|payload| payload.role == wire::PayloadRole::Weights).unwrap().source = object.slice().clone().into();
        std::fs::write(&state_path, vec![0xff; state_bytes.len()]).unwrap();
        let mut changed_state = root.stage("model", "changed-state").unwrap();
        let error = publish_reusing_cached_weights(&request, &key, Destination::Cache(&root, &mut changed_state), &[object]).unwrap_err();
        assert!(error.to_string().contains("bytes do not match"), "{error}");
        let _ = std::fs::remove_dir_all(&root_dir);
    }

    #[test]
    fn publish_never_replaces_an_existing_destination_directory() {
        let root = scratch("noreplace");
        let destination = root.join("core");
        std::fs::create_dir(&destination).unwrap();
        std::fs::write(destination.join("user-file"), b"keep").unwrap();
        let sentinel = destination.join("model.safetensors");
        assert!(!sentinel.exists());
        let request = PublishRequest {
            core: wire::CoreBody {
                format_version: schema::FORMAT_VERSION,
                core_id: vec![1; 32],
                model_identity: "model".into(),
                hardware_identity: "sm120".into(),
                publisher: None,
                frontend: None,
                sampling_defaults: None,
                payloads: vec![],
                assets: vec![],
                deployments: vec![],
                adapter: None,
            },
            payloads: vec![],
            deployments: vec![PublishDeployment {
                body: wire::DeploymentBody {
                    deployment_id: "sm120-tp1".into(),
                    architecture: vec![12, 0],
                    tensor_parallel: 1,
                    contract: Some(crate::runtime_core::wire::ServingContract::default()),
                    ..Default::default()
                },
                ranks: vec![],
                payloads: vec![],
            }],
            core_id: [1; 32],
            public_key: [2; 32],
            accepted: "example".into(),
            no_weights: false,
        };
        let key = ring::signature::Ed25519KeyPair::from_pkcs8(
            ring::signature::Ed25519KeyPair::generate_pkcs8(&ring::rand::SystemRandom::new())
                .unwrap()
                .as_ref(),
        )
        .unwrap();
        assert!(publish(&request, &key, Destination::Directory(&destination)).is_err());
        assert_eq!(
            std::fs::read(destination.join("user-file")).unwrap(),
            b"keep"
        );
        assert!(!sentinel.exists());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn failed_publication_leaves_no_partial_public_tree() {
        let root = scratch("partial");
        let destination = root.join("core");
        let bytes = b"payload".to_vec();
        let path = root.join("payload.bin");
        std::fs::write(&path, &bytes).unwrap();
        let request = PublishRequest {
            core: wire::CoreBody {
                format_version: schema::FORMAT_VERSION,
                core_id: vec![1; 32],
                model_identity: "model".into(),
                hardware_identity: "sm120".into(),
                publisher: Some(wire::PublisherMetadata {
                    namespace: "example".into(),
                    official_source: String::new(),
                    development: false,
                    license_name: String::new(),
                    license_link: String::new(),
                    ranks: 1,
                }),
                frontend: None,
                sampling_defaults: None,
                payloads: vec![],
                assets: vec![],
                deployments: vec![],
                adapter: None,
            },
            payloads: vec![],
            deployments: vec![PublishDeployment {
                body: wire::DeploymentBody {
                    deployment_id: "sm120-tp1".into(),
                    architecture: vec![12, 0],
                    tensor_parallel: 1,
                    contract: None,
                    ..Default::default()
                },
                ranks: vec![PublishRank {
                    body: wire::RankBody {
                        rank: 0,
                        deployment_id: "sm120-tp1".into(),
                        allocations: vec![],
                        initializers: vec![],
                        ..Default::default()
                    },
                    payloads: vec![PublishPayload {
                        role: wire::PayloadRole::Weights,
                        relative: "weights/layer-000.safetensors".into(),
                        source: pin_file(&path, bytes.len() as u64).unwrap().into(),
                        id: PayloadId::of(b"other"),
                        tensor: None,
                    }],
                    resources: vec![],
                }],
                payloads: vec![],
            }],
            core_id: [1; 32],
            public_key: [2; 32],
            accepted: "example".into(),
            no_weights: false,
        };
        let key = ring::signature::Ed25519KeyPair::from_pkcs8(
            ring::signature::Ed25519KeyPair::generate_pkcs8(&ring::rand::SystemRandom::new())
                .unwrap()
                .as_ref(),
        )
        .unwrap();
        assert!(publish(&request, &key, Destination::Directory(&destination)).is_err());
        assert!(!destination.exists());
        let leftovers: Vec<_> = std::fs::read_dir(&root)
            .unwrap()
            .flatten()
            .map(|entry| entry.file_name().to_string_lossy().into_owned())
            .filter(|name| name.contains("flare") || name == "core")
            .collect();
        assert!(leftovers.is_empty(), "{leftovers:?}");
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn publish_rejects_traversal_paths_before_writing() {
        let root = scratch("traversal");
        let outside = root.parent().unwrap().join("flare-export-escape");
        let payload_path = root.join("payload.bin");
        std::fs::write(&payload_path, b"bytes").unwrap();
        let request = PublishRequest {
            core: wire::CoreBody {
                format_version: schema::FORMAT_VERSION,
                core_id: vec![1; 32],
                model_identity: "model".into(),
                hardware_identity: "sm120".into(),
                publisher: Some(wire::PublisherMetadata {
                    namespace: "example".into(),
                    official_source: String::new(),
                    development: false,
                    license_name: String::new(),
                    license_link: String::new(),
                    ranks: 1,
                }),
                frontend: None,
                sampling_defaults: None,
                payloads: vec![],
                assets: vec![],
                deployments: vec![],
                adapter: None,
            },
            payloads: vec![],
            deployments: vec![PublishDeployment {
                body: wire::DeploymentBody {
                    deployment_id: "../escape".into(),
                    architecture: vec![12, 0],
                    tensor_parallel: 1,
                    contract: None,
                    ..Default::default()
                },
                ranks: vec![],
                payloads: vec![],
            }],
            core_id: [1; 32],
            public_key: [2; 32],
            accepted: "example".into(),
            no_weights: false,
        };
        let key = ring::signature::Ed25519KeyPair::from_pkcs8(
            ring::signature::Ed25519KeyPair::generate_pkcs8(&ring::rand::SystemRandom::new())
                .unwrap()
                .as_ref(),
        )
        .unwrap();
        assert!(publish(&request, &key, Destination::Directory(&root)).is_err());
        assert!(!outside.exists());
        assert!(!root.join("model.safetensors").exists());
        assert_eq!(std::fs::read_dir(&root).unwrap().count(), 1);
    }

    #[test]
    fn publish_writes_signed_directory_and_seals_executables() {
        use crate::core::protection::{self, Selection};
        use crate::runtime_core::Publisher;
        use ring::signature::KeyPair;

        let root = scratch("publish");
        let weight_bytes = b"prepared weights".to_vec();
        let weight_path = root.join("layer.prepared");
        std::fs::write(&weight_path, &weight_bytes).unwrap();
        let cubin_plaintext = b"fake cubin bytes".to_vec();
        let cubin_path = root.join("kernel.plain");
        std::fs::write(&cubin_path, &cubin_plaintext).unwrap();
        let graph_plaintext = b"fake graph record".to_vec();
        let graph_path = root.join("graph.plain");
        std::fs::write(&graph_path, &graph_plaintext).unwrap();
        let id = PayloadId::of(&weight_bytes);
        let tokenizer = b"{\"model\":{\"type\":\"WordLevel\"}}".to_vec();
        let frontend_path = root.join("tokenizer.bytes");
        std::fs::write(&frontend_path, &tokenizer).unwrap();
        let frontend_id = PayloadId::of(&tokenizer);
        let rng = ring::rand::SystemRandom::new();
        let pkcs8 = ring::signature::Ed25519KeyPair::generate_pkcs8(&rng).unwrap();
        let key = ring::signature::Ed25519KeyPair::from_pkcs8(pkcs8.as_ref()).unwrap();
        let public_key: [u8; 32] = key.public_key().as_ref().try_into().unwrap();
        let core_id = [9u8; 32];
        let core = wire::CoreBody {
            format_version: schema::FORMAT_VERSION,
            core_id: core_id.to_vec(),
            model_identity: "model".into(),
            hardware_identity: "sm120".into(),
            publisher: Some(wire::PublisherMetadata {
                namespace: "example".into(),
                official_source: "https://huggingface.co/example/model".into(),
                development: false,
                license_name: "Example".into(),
                license_link: String::new(),
                ranks: 1,
            }),
            frontend: Some(crate::runtime_core::wire::FrontendSettings::default()),
            sampling_defaults: Some(
                crate::runtime_core::wire::DefaultSamplingParameters::default(),
            ),
            payloads: vec![],
            assets: vec![wire::FrontendAsset {
                name: "tokenizer".into(),
                payload: Some(wire::PayloadUse {
                    slice: Some(wire::PayloadSlice {
                        payload_id: frontend_id.as_bytes().to_vec(),
                        offset: 0,
                        nbytes: tokenizer.len() as u64,
                    }),
                    role: wire::PayloadRole::Frontend as i32,
                }),
                sha256: crate::core::protection::sha256(&tokenizer).to_vec(),
            }],
            deployments: vec![],
            adapter: None,
        };
        let rank = wire::RankBody {
            rank: 0,
            deployment_id: "sm120-tp1".into(),
            context: Some(crate::runtime_core::wire::Context::default()),
            reservations: vec![],
            allocations: vec![wire::Allocation {
                name: "device-0".into(),
                nbytes: weight_bytes.len() as u64,
                alignment: 256,
                address: Some(0x1000),
                memory: 0,
                sizing: None,
                relocations: vec![],
            }],
            initializers: vec![
                wire::Initializer {
                    allocation: "device-0".into(),
                    destination_offset: 0,
                    source: Some(wire::PayloadUse {
                        slice: Some(wire::PayloadSlice {
                            payload_id: id.as_bytes().to_vec(),
                            offset: 0,
                            nbytes: 8,
                        }),
                        role: wire::PayloadRole::Weights as i32,
                    }),
                },
                wire::Initializer {
                    allocation: "device-0".into(),
                    destination_offset: 8,
                    source: Some(wire::PayloadUse {
                        slice: Some(wire::PayloadSlice {
                            payload_id: id.as_bytes().to_vec(),
                            offset: 8,
                            nbytes: weight_bytes.len() as u64 - 8,
                        }),
                        role: wire::PayloadRole::Weights as i32,
                    }),
                },
            ],
            strided_initializers: vec![],
            payloads: vec![],
            resources: vec![],
            modules: vec![wire::Module {
                name: "kernel".into(),
                cubin: 0,
                globals: vec![],
            }],
            functions: vec![wire::Function {
                module: "kernel".into(),
                symbol: "decode".into(),
                parameter_sizes: vec![],
                attributes: vec![],
            }],
            graphs: vec![wire::Graph {
                name: "decode".into(),
                flags: 0,
                resource: 1,
                node_count: 1,
                edge_count: 0,
                functions: vec![0],
                min_compute_sms: 0,
                max_cluster_size: 0,
                allocations: vec![],
            }],
            events: vec![],
            peers: vec![],
            execution: None,
            roce: None,
            prepared_weights: None,
            compressed_prepared_weights: None,
            external_extents: vec![],
            adapter_base_spans: vec![],
        };
        let request = PublishRequest {
            core,
            payloads: vec![PublishPayload {
                role: wire::PayloadRole::Frontend,
                relative: String::new(),
                source: pin_file(&frontend_path, tokenizer.len() as u64).unwrap().into(),
                id: frontend_id,
                tensor: Some("frontend.tokenizer".into()),
            }],
            deployments: vec![PublishDeployment {
                body: wire::DeploymentBody {
                    deployment_id: "sm120-tp1".into(),
                    architecture: vec![12, 0],
                    tensor_parallel: 1,
                    contract: Some(crate::runtime_core::wire::ServingContract::default()),
                    ..Default::default()
                },
                payloads: vec![],
                ranks: vec![PublishRank {
                    body: rank,
                    payloads: vec![PublishPayload {
                        role: wire::PayloadRole::Weights,
                        relative: "weights/layer-000.safetensors".into(),
                        source: pin_file(&weight_path, weight_bytes.len() as u64).unwrap().into(),
                        id,
                        tensor: None,
                    }],
                    resources: vec![
                        PublishResource {
                            kind: wire::ExecutableKind::Cubin,
                            path: cubin_path,
                            nbytes: cubin_plaintext.len() as u64,
                        },
                        PublishResource {
                            kind: wire::ExecutableKind::Graph,
                            path: graph_path,
                            nbytes: graph_plaintext.len() as u64,
                        },
                    ],
                }],
            }],
            core_id,
            public_key,
            accepted: "example".into(),
            no_weights: false,
        };
        let published = publish(&request, &key, Destination::Directory(&root)).unwrap();
        assert_eq!(published.payloads.len(), 4);
        let publisher = Publisher {
            name: "Example".into(),
            namespace: "example".into(),
            public_key,
            development: false,
        };
        let metadata = crate::core::reader::Metadata::open(&root).unwrap();
        assert_eq!(metadata.envelope, published.manifest);
        let verified = protection::verify(
            &metadata.envelope,
            &[publisher],
            Selection::Deployment {
                deployment: 0,
                rank: Some(0),
            },
        )
        .unwrap();
        let catalog = verified.catalog().clone();
        let files = metadata
            .payloads(&catalog, [id.as_bytes().as_slice()])
            .unwrap();
        files.verify().unwrap();
        let mut stored_weight = Vec::new();
        files
            .get(id.as_bytes())
            .unwrap()
            .copy_to(&mut stored_weight)
            .unwrap();
        assert_eq!(stored_weight, weight_bytes);
        let coalesced = &verified.ranks()[0].initializers;
        assert_eq!(coalesced.len(), 1);
        assert_eq!(coalesced[0].allocation, "device-0");
        assert_eq!(coalesced[0].destination_offset, 0);
        let coalesced_source = coalesced[0]
            .source
            .as_ref()
            .unwrap()
            .slice
            .as_ref()
            .unwrap();
        assert_eq!(coalesced_source.offset, 0);
        assert_eq!(coalesced_source.nbytes, weight_bytes.len() as u64);
        let authorized = verified.authorize("example").unwrap();
        let resource = &authorized.verified().ranks()[0].resources[0];
        let path = metadata
            .locations
            .locations
            .iter()
            .find(|location| {
                location.payload_id == resource.stored.as_ref().unwrap().payload_id
            })
            .unwrap();
        let (_, file) = container::open_relative(&root, &path.file).unwrap();
        let container = container::Container::open_pinned(file).unwrap();
        let slice = container.tensor(&path.tensor).unwrap();
        let mut stored = Vec::new();
        slice.copy_to(&mut stored).unwrap();
        let plaintext = authorized.open_resource(resource, &stored).unwrap();
        assert_eq!(plaintext, cubin_plaintext);
        assert!(root.join("weights/layer-000.safetensors").exists());
        assert!(
            root.join("deployments/sm120-tp1/rank-0/kernels.safetensors")
                .exists()
        );
        assert!(
            root.join("deployments/sm120-tp1/rank-0/graphs.safetensors")
                .exists()
        );
        let primary = container::Container::open(&root.join("model.safetensors")).unwrap();
        let mut embedded = Vec::new();
        primary
            .tensor("frontend.tokenizer")
            .unwrap()
            .copy_to(&mut embedded)
            .unwrap();
        assert_eq!(embedded, tokenizer);
    }

    #[test]
    fn identical_rank_executable_groups_install_one_companion() {
        use crate::core::cache::Root;
        use crate::core::protection::{self, Selection};
        use crate::runtime_core::Publisher;
        use ring::signature::KeyPair;

        let work = scratch("identical-rank-executables");
        let source_dir = work.join("sources");
        std::fs::create_dir_all(&source_dir).unwrap();
        let cubin = b"identical executable cubin bytes".to_vec();
        let graph = b"identical executable graph bytes".to_vec();
        let cubin_path = source_dir.join("kernel.cubin");
        let graph_path = source_dir.join("graph.bin");
        std::fs::write(&cubin_path, &cubin).unwrap();
        std::fs::write(&graph_path, &graph).unwrap();
        let rng = ring::rand::SystemRandom::new();
        let pkcs8 = ring::signature::Ed25519KeyPair::generate_pkcs8(&rng).unwrap();
        let key = ring::signature::Ed25519KeyPair::from_pkcs8(pkcs8.as_ref()).unwrap();
        let public_key: [u8; 32] = key.public_key().as_ref().try_into().unwrap();
        let core_id = [17u8; 32];
        let deployment_id = "sm120-tp2";
        let rank = |number: u32| wire::RankBody {
            rank: number,
            deployment_id: deployment_id.into(),
            context: Some(crate::runtime_core::wire::Context::default()),
            allocations: vec![wire::Allocation {
                name: "storage".into(),
                nbytes: 1,
                alignment: 256,
                address: Some(0x1000),
                memory: 0,
                sizing: None,
                relocations: vec![],
            }],
            modules: vec![wire::Module {
                name: "kernel".into(),
                cubin: 0,
                globals: vec![],
            }],
            functions: vec![wire::Function {
                module: "kernel".into(),
                symbol: "decode".into(),
                parameter_sizes: vec![],
                attributes: vec![],
            }],
            graphs: vec![wire::Graph {
                name: "decode".into(),
                resource: 1,
                node_count: 1,
                edge_count: 0,
                functions: vec![0],
                ..Default::default()
            }],
            ..Default::default()
        };
        let request = PublishRequest {
            core: wire::CoreBody {
                format_version: schema::FORMAT_VERSION,
                core_id: core_id.to_vec(),
                model_identity: "model".into(),
                hardware_identity: "sm120".into(),
                publisher: Some(wire::PublisherMetadata {
                    namespace: "example".into(),
                    official_source: "https://huggingface.co/example/model".into(),
                    development: false,
                    license_name: String::new(),
                    license_link: String::new(),
                    ranks: 2,
                }),
                frontend: Some(crate::runtime_core::wire::FrontendSettings::default()),
                sampling_defaults: Some(
                    crate::runtime_core::wire::DefaultSamplingParameters::default(),
                ),
                payloads: vec![],
                assets: vec![],
                deployments: vec![],
                adapter: None,
            },
            payloads: vec![],
            deployments: vec![PublishDeployment {
                body: wire::DeploymentBody {
                    deployment_id: deployment_id.into(),
                    architecture: vec![12, 0],
                    tensor_parallel: 2,
                    contract: Some(crate::runtime_core::wire::ServingContract::default()),
                    ..Default::default()
                },
                ranks: (0..2)
                    .map(|number| PublishRank {
                        body: rank(number),
                        payloads: vec![],
                        resources: vec![
                            PublishResource {
                                kind: wire::ExecutableKind::Cubin,
                                path: cubin_path.clone(),
                                nbytes: cubin.len() as u64,
                            },
                            PublishResource {
                                kind: wire::ExecutableKind::Graph,
                                path: graph_path.clone(),
                                nbytes: graph.len() as u64,
                            },
                        ],
                    })
                    .collect(),
                payloads: vec![],
            }],
            core_id,
            public_key,
            accepted: "example".into(),
            no_weights: false,
        };
        let publisher = Publisher {
            name: "Example".into(),
            namespace: "example".into(),
            public_key,
            development: false,
        };

        let verify = |directory: &Path| {
            let metadata = crate::core::reader::Metadata::open(directory).unwrap();
            let verified = protection::verify(
                &metadata.envelope,
                std::slice::from_ref(&publisher),
                Selection::Deployment {
                    deployment: 0,
                    rank: None,
                },
            )
            .unwrap();
            let authorized = verified.authorize("example").unwrap();
            let ranks = authorized.verified().ranks();
            assert_eq!(ranks.len(), 2);
            for rank in ranks {
                for (resource, expected) in [
                    (&rank.resources[0], cubin.as_slice()),
                    (&rank.resources[1], graph.as_slice()),
                ] {
                    let stored = resource.stored.as_ref().unwrap();
                    let files = metadata
                        .payloads(authorized.verified().catalog(), [stored.payload_id.as_slice()])
                        .unwrap();
                    files.verify().unwrap();
                    let mut bytes = vec![0u8; stored.nbytes as usize];
                    files
                        .get(&stored.payload_id)
                        .unwrap()
                        .read_at(stored.offset, &mut bytes)
                        .unwrap();
                    assert_eq!(authorized.open_resource(resource, &bytes).unwrap(), expected);
                }
            }
            assert!(
                directory
                    .join("deployments/sm120-tp2/rank-0/kernels.safetensors")
                    .is_file()
            );
            assert!(
                directory
                    .join("deployments/sm120-tp2/rank-0/graphs.safetensors")
                    .is_file()
            );
            assert!(
                !directory
                    .join("deployments/sm120-tp2/rank-1/kernels.safetensors")
                    .exists()
            );
            assert!(
                !directory
                    .join("deployments/sm120-tp2/rank-1/graphs.safetensors")
                    .exists()
            );
        };

        let directory = work.join("directory");
        std::fs::create_dir_all(&directory).unwrap();
        let published = publish(&request, &key, Destination::Directory(&directory)).unwrap();
        assert_eq!(published.payloads.len(), 2);
        verify(&directory);
        drop(published);

        let cache_dir = work.join("cache");
        std::fs::create_dir_all(&cache_dir).unwrap();
        let root = Root::open(&cache_dir).unwrap();
        let mut staging = root.stage("model", "entry").unwrap();
        let published =
            publish(&request, &key, Destination::Cache(&root, &mut staging)).unwrap();
        assert_eq!(published.payloads.len(), 2);
        let entry = staging.commit().unwrap();
        verify(entry.directory());
        drop(published);
        drop(entry);
        drop(root);
        drop(request);
        let _ = std::fs::remove_dir_all(&work);
    }

    #[test]
    fn duplicate_payload_paths_are_rejected() {
        let source = scratch("a-source");
        let output = scratch("a-output");
        let part = write_source(&source, "storage.bin", b"abcd");
        let span = CapturedSpan {
            allocation: "device-0".into(),
            destination_offset: 0,
            source_offset: 0,
            nbytes: 4,
        };
        let ranks = vec![CapturedRank {
            rank: 0,
            groups: vec![
                group("weights/layer-000.safetensors", vec![span.clone()]),
                group("weights/layer-000.safetensors", vec![span]),
            ],
            sources: vec![part],
        }];
        assert!(assemble(&output, &ranks).is_err());
    }

    #[test]
    fn run_payload_workers_orders_handles_errors_and_catches_panics() {
        use std::sync::Mutex;

        let empty = run_payload_workers::<usize, String>(
            0,
            MAX_PAYLOAD_INSTALL_WORKERS,
            |_| 0,
            |index| Ok(index),
            |err| format!("spawn: {err}"),
            || "panic".to_string(),
        )
        .unwrap();
        assert!(empty.is_empty());

        // Single-worker path: visits items largest-first, returns declared order,
        // halts on first error, and converts panics through on_panic.
        let weights = [10u64, 40, 20, 30];
        let visited = Mutex::new(Vec::new());
        let outputs = run_payload_workers::<usize, String>(
            weights.len(),
            1,
            |index| weights[index],
            |index| {
                visited.lock().unwrap().push(index);
                Ok(index * 10)
            },
            |err| format!("spawn: {err}"),
            || "panic".to_string(),
        )
        .unwrap();
        assert_eq!(*visited.lock().unwrap(), vec![1, 3, 2, 0]);
        assert_eq!(outputs, vec![0, 10, 20, 30]);

        let visited_before_err = Mutex::new(Vec::new());
        let err = run_payload_workers::<usize, String>(
            weights.len(),
            1,
            |index| weights[index],
            |index| {
                visited_before_err.lock().unwrap().push(index);
                if index == 3 {
                    return Err("failed at 3".to_string());
                }
                Ok(index)
            },
            |err| format!("spawn: {err}"),
            || "panic".to_string(),
        )
        .unwrap_err();
        assert_eq!(err, "failed at 3");
        assert_eq!(*visited_before_err.lock().unwrap(), vec![1, 3]);

        let visited_before_panic = Mutex::new(Vec::new());
        let panic_err = run_payload_workers::<usize, String>(
            weights.len(),
            1,
            |index| weights[index],
            |index| {
                visited_before_panic.lock().unwrap().push(index);
                if index == 3 {
                    panic!("simulated single-worker panic");
                }
                Ok(index)
            },
            |err| format!("spawn: {err}"),
            || "worker panicked".to_string(),
        )
        .unwrap_err();
        assert_eq!(panic_err, "worker panicked");
        assert_eq!(*visited_before_panic.lock().unwrap(), vec![1, 3]);

        // Multi-worker path: restores declared 0..len output order and handles
        // both errors and panics without unwinding.
        let multi_weights = [1u64, 8, 2, 7, 3, 6, 4, 5];
        let multi_out = run_payload_workers::<usize, String>(
            multi_weights.len(),
            4,
            |index| multi_weights[index],
            |index| Ok(index + 100),
            |err| format!("spawn: {err}"),
            || "panic".to_string(),
        )
        .unwrap();
        assert_eq!(multi_out, (100..108).collect::<Vec<_>>());

        let multi_err = run_payload_workers::<usize, String>(
            multi_weights.len(),
            4,
            |index| multi_weights[index],
            |index| {
                if index == 1 {
                    return Err("multi failure".to_string());
                }
                Ok(index)
            },
            |err| format!("spawn: {err}"),
            || "panic".to_string(),
        )
        .unwrap_err();
        assert_eq!(multi_err, "multi failure");

        let multi_panic = run_payload_workers::<usize, String>(
            multi_weights.len(),
            4,
            |index| multi_weights[index],
            |index| {
                if index == 1 {
                    panic!("simulated multi-worker panic");
                }
                Ok(index)
            },
            |err| format!("spawn: {err}"),
            || "multi panic caught".to_string(),
        )
        .unwrap_err();
        assert_eq!(multi_panic, "multi panic caught");
    }

    #[test]
    fn lazy_path_sources_publish_1500_companions_with_o1_open_fds() {
        use std::sync::{
            Arc,
            atomic::{AtomicBool, AtomicUsize, Ordering},
        };

        let work = scratch("lazy-1500-path-sources");
        let raw_dir = work.join("raw");
        let wrapped_dir = work.join("wrapped");
        let out_dir = work.join("out");
        std::fs::create_dir_all(&raw_dir).unwrap();
        std::fs::create_dir_all(&wrapped_dir).unwrap();
        std::fs::create_dir_all(&out_dir).unwrap();

        #[cfg(target_os = "linux")]
        let canonical_work = std::fs::canonicalize(&work).unwrap();
        #[cfg(target_os = "linux")]
        fn open_fds_in_work(prefix: &Path) -> usize {
            std::fs::read_dir("/proc/self/fd")
                .map(|entries| {
                    entries
                        .flatten()
                        .filter(|entry| {
                            std::fs::read_link(entry.path())
                                .is_ok_and(|target| target.starts_with(prefix))
                        })
                        .count()
                })
                .unwrap_or(0)
        }

        let total = 1_500usize;
        let payload_len = 64u64;
        let mut payloads = Vec::with_capacity(total);
        let mut initializers = Vec::with_capacity(total);
        let mut expected_bytes: Vec<(String, PayloadId, Option<PathBuf>)> = Vec::with_capacity(total);

        for idx in 0..total {
            let mut bytes = vec![0u8; payload_len as usize];
            let idx_bytes = (idx as u64).to_le_bytes();
            bytes[..8].copy_from_slice(&idx_bytes);
            for (b_idx, slot) in bytes[8..].iter_mut().enumerate() {
                *slot = ((idx.wrapping_mul(131) ^ (idx >> 8) + b_idx * 17 + 7) & 0xff) as u8;
            }
            let id = PayloadId::of(&bytes);
            let relative = format!("weights/shard-{:02}/atom-{:04}.safetensors", idx % 4, idx);
            if idx % 2 == 0 {
                // Pre-wrapped single-tensor companion: exercised through hardlink fast path.
                let wrapped_path = wrapped_dir.join(format!("atom-{idx:04}.safetensors"));
                let mut file = File::create(&wrapped_path).unwrap();
                let mut writer = ContainerWriter::new(&mut file, container::PAYLOAD_FORMAT).unwrap();
                writer
                    .add(
                        container::COMPANION_TENSOR,
                        payload_len,
                        Source::Bytes(bytes),
                    )
                    .unwrap();
                writer.finish().unwrap();
                drop(file);
                let offset = container_base(&wrapped_path).unwrap();
                payloads.push(PublishPayload::from_path(
                    wire::PayloadRole::Weights,
                    relative.clone(),
                    wrapped_path.clone(),
                    offset,
                    payload_len,
                    id,
                    None,
                ));
                expected_bytes.push((relative, id, Some(wrapped_path)));
            } else {
                // Raw byte file: exercised through streaming companion-wrap path.
                let raw_path = raw_dir.join(format!("atom-{idx:04}.bin"));
                std::fs::write(&raw_path, &bytes).unwrap();
                payloads.push(PublishPayload::from_path(
                    wire::PayloadRole::Weights,
                    relative.clone(),
                    raw_path,
                    0,
                    payload_len,
                    id,
                    None,
                ));
                expected_bytes.push((relative, id, None));
            }
            initializers.push(wire::Initializer {
                allocation: "device-0".into(),
                destination_offset: (idx as u64) * payload_len,
                source: Some(wire::PayloadUse {
                    slice: Some(wire::PayloadSlice {
                        payload_id: id.as_bytes().to_vec(),
                        offset: 0,
                        nbytes: payload_len,
                    }),
                    role: wire::PayloadRole::Weights as i32,
                }),
            });
        }

        #[cfg(target_os = "linux")]
        {
            let held_fds = open_fds_in_work(&canonical_work);
            assert_eq!(
                held_fds, 0,
                "constructing 1,500 PayloadSource::Path payloads must hold zero open FDs in the workspace"
            );
        }

        let graph_path = work.join("graph.bin");
        std::fs::write(&graph_path, b"lazy-graph").unwrap();

        let key_bytes =
            ring::signature::Ed25519KeyPair::generate_pkcs8(&ring::rand::SystemRandom::new())
                .unwrap();
        let key = ring::signature::Ed25519KeyPair::from_pkcs8(key_bytes.as_ref()).unwrap();
        let public_key: [u8; 32] = ring::signature::KeyPair::public_key(&key)
            .as_ref()
            .try_into()
            .unwrap();

        let request = PublishRequest {
            core: wire::CoreBody {
                model_identity: "example/lazy-path-1500".into(),
                hardware_identity: "sm120".into(),
                frontend: Some(Default::default()),
                sampling_defaults: Some(Default::default()),
                publisher: Some(wire::PublisherMetadata {
                    namespace: "example".into(),
                    official_source: "https://huggingface.co/example/lazy".into(),
                    license_name: "Example".into(),
                    ..Default::default()
                }),
                ..Default::default()
            },
            payloads: vec![],
            deployments: vec![PublishDeployment {
                body: wire::DeploymentBody {
                    deployment_id: "sm120-tp1".into(),
                    architecture: vec![12, 0],
                    tensor_parallel: 1,
                    contract: Some(crate::runtime_core::wire::ServingContract::default()),
                    ..Default::default()
                },
                ranks: vec![PublishRank {
                    body: wire::RankBody {
                        rank: 0,
                        deployment_id: "sm120-tp1".into(),
                        context: Some(Default::default()),
                        allocations: vec![wire::Allocation {
                            name: "device-0".into(),
                            nbytes: (total as u64) * payload_len,
                            alignment: 4096,
                            ..Default::default()
                        }],
                        initializers,
                        graphs: vec![wire::Graph {
                            name: "decode".into(),
                            resource: 0,
                            node_count: 1,
                            ..Default::default()
                        }],
                        ..Default::default()
                    },
                    payloads,
                    resources: vec![PublishResource {
                        kind: wire::ExecutableKind::Graph,
                        path: graph_path,
                        nbytes: 10,
                    }],
                }],
                payloads: vec![],
            }],
            core_id: [91u8; 32],
            public_key,
            accepted: "example".into(),
            no_weights: false,
        };

        let stop_monitor = Arc::new(AtomicBool::new(false));
        let peak_fds = Arc::new(AtomicUsize::new(0));
        #[cfg(target_os = "linux")]
        let monitor = {
            let stop = stop_monitor.clone();
            let peak = peak_fds.clone();
            let prefix = canonical_work.clone();
            std::thread::spawn(move || {
                while !stop.load(Ordering::Acquire) {
                    let count = open_fds_in_work(&prefix);
                    peak.fetch_max(count, Ordering::Relaxed);
                    std::thread::sleep(std::time::Duration::from_millis(1));
                }
            })
        };

        let published = publish(&request, &key, Destination::Directory(&out_dir)).unwrap();
        stop_monitor.store(true, Ordering::Release);
        #[cfg(target_os = "linux")]
        {
            monitor.join().unwrap();
            let peak = peak_fds.load(Ordering::Relaxed);
            let max_expected_fds = MAX_PAYLOAD_INSTALL_WORKERS * 4;
            assert!(
                peak <= max_expected_fds,
                "publishing 1,500 lazy path payloads must stay O(1) in open FDs (peak={peak}, limit={max_expected_fds})"
            );
            assert_eq!(
                open_fds_in_work(&canonical_work),
                0,
                "all companion file descriptors must be dropped after publish completes"
            );
        }

        // All 1,500 weight companions + 1 graph companion published.
        assert_eq!(published.payloads.len(), total + 1);
        for (idx, (relative, expected_id, wrapped_src)) in expected_bytes.iter().enumerate() {
            let dest = out_dir.join(relative);
            assert!(dest.is_file(), "missing companion #{idx}: {relative}");
            // Verify hardlink inode sharing for pre-wrapped companions on Linux, and SHA-256 on sample + boundaries.
            #[cfg(target_os = "linux")]
            if let Some(src) = wrapped_src {
                use std::os::unix::fs::MetadataExt;
                let src_meta = std::fs::metadata(src).unwrap();
                let dst_meta = std::fs::metadata(&dest).unwrap();
                assert_eq!(
                    (src_meta.dev(), src_meta.ino()),
                    (dst_meta.dev(), dst_meta.ino()),
                    "pre-wrapped companion #{idx} must be hardlinked"
                );
            }
            if idx < 16 || idx >= total - 16 || idx % 61 == 0 {
                let container = container::Container::open(&dest).unwrap();
                let slice = container.tensor(container::COMPANION_TENSOR).unwrap();
                assert_eq!(slice.digest().unwrap(), *expected_id);
            }
        }

        // Verify lazy PayloadSource::Path rejects a mutated source file on publish.
        let bad_dir = work.join("out-corrupt");
        std::fs::create_dir_all(&bad_dir).unwrap();
        let mutated_raw = raw_dir.join("atom-0001.bin");
        let mut bad_bytes = std::fs::read(&mutated_raw).unwrap();
        bad_bytes[0] ^= 0xff;
        std::fs::write(&mutated_raw, &bad_bytes).unwrap();
        let err = publish(&request, &key, Destination::Directory(&bad_dir))
            .unwrap_err()
            .to_string();
        assert!(err.contains("do not match"), "unexpected error: {err}");

        let _ = std::fs::remove_dir_all(&work);
    }

    #[test]
    fn parallel_executable_compression_matches_serial_bytes_across_waves_and_spills() {
        let work = scratch("parallel-exec-match");
        let mut resources = Vec::new();
        let mut plaintexts = Vec::new();
        for idx in 0..19usize {
            // Mix tiny, medium, and spill-sized inputs (> 16 KiB test threshold) to exercise
            // both in-memory wave buffering, wave boundaries, and spill temp-file cleanup.
            let len = match idx % 4 {
                0 => 24 * 1024 + idx * 17,
                1 => 9 * 1024 + idx * 31,
                2 => 3 * 1024 + idx * 13,
                _ => 512 + idx * 7,
            };
            let bytes: Vec<u8> = (0..len)
                .map(|i| ((i.wrapping_mul(37).wrapping_add(idx * 131)) & 0xff) as u8)
                .collect();
            let path = work.join(format!("res-{idx:02}.bin"));
            std::fs::write(&path, &bytes).unwrap();
            resources.push(PublishResource {
                kind: wire::ExecutableKind::Cubin,
                path,
                nbytes: bytes.len() as u64,
            });
            plaintexts.push(bytes);
        }

        // Serial reference using compress_stream directly.
        let mut serial_bytes = Vec::new();
        let mut serial_spans = Vec::new();
        let mut serial_end = 0u64;
        for (idx, resource) in resources.iter().enumerate() {
            let compressed = compress_stream(
                std::io::BufReader::new(File::open(&resource.path).unwrap()),
                resource.nbytes,
                &mut serial_bytes,
            )
            .unwrap();
            serial_end += compressed.stored_nbytes;
            serial_spans.push((
                idx as u64 + 1,
                resource.nbytes,
                serial_end,
                compressed.chunk_sha256,
            ));
        }

        // Parallel multi-wave with 24 KiB wave cap and 16 KiB spill threshold.
        let staging_dir = work.join("staging");
        std::fs::create_dir_all(&staging_dir).unwrap();
        let indices: Vec<usize> = (0..resources.len()).collect();
        let group = ExecutableGroup {
            resources: &resources,
            indices: &indices,
            rank_id: 0,
            relative: "deployments/test/rank-0/kernels.safetensors",
        };
        let test_limits = ExecutableWaveLimits {
            wave_bytes: 24 * 1024,
            spill_threshold: 16 * 1024,
        };
        let mut parallel_bytes = Vec::new();
        let mut resource_id = 1u64;
        let progress = crate::startup::StartupProgress::silent();
        let phase = progress.phase("test", None);
        let (parallel_end, parallel_spans) = compress_executable_group_with_limits(
            &group,
            &mut resource_id,
            SpillTarget::Directory(&staging_dir),
            &mut parallel_bytes,
            &phase,
            ExecutableWaveLimits { ..test_limits },
        )
        .unwrap();

        assert_eq!(parallel_bytes, serial_bytes);
        assert_eq!(parallel_end, serial_end);
        assert_eq!(parallel_spans, serial_spans);
        assert_eq!(resource_id, resources.len() as u64 + 1);
        assert_eq!(
            std::fs::read_dir(&staging_dir).unwrap().count(),
            0,
            "all spill temp files must be cleaned up"
        );

        // Cache SpillTarget allocates spill files under staging/incoming via Transaction
        // (outside staging/trees) so concurrent Root::collect() never sees uncoordinated
        // temp files or fails with NotFound.
        let cache_dir = work.join("cache-spill");
        std::fs::create_dir_all(&cache_dir).unwrap();
        let cache_root = crate::core::cache::Root::open(&cache_dir).unwrap();
        {
            let (_file, guard) = create_spill_file(SpillTarget::Cache(&cache_root), 0, 0).unwrap();
            assert!(
                guard.path().starts_with(cache_dir.join("staging").join("incoming")),
                "cache spill must live under staging/incoming, got {}",
                guard.path().display()
            );
            let trees = cache_dir.join("staging").join("trees");
            if trees.exists() {
                assert_eq!(
                    std::fs::read_dir(&trees).unwrap().count(),
                    0,
                    "cache spill must not create files inside staging/trees"
                );
            }
            // Concurrent GC while a leased spill exists succeeds without removing the leased file.
            cache_root.collect().unwrap();
            assert!(guard.path().exists(), "leased spill must survive Root::collect()");
        }
        cache_root.collect().unwrap();
        let incoming = cache_dir.join("staging").join("incoming");
        if incoming.exists() {
            assert_eq!(
                std::fs::read_dir(&incoming).unwrap().count(),
                0,
                "cache spill files must be unlinked on guard drop"
            );
        }
        let mut cache_bytes = Vec::new();
        let mut cache_res_id = 1u64;
        let (cache_end, cache_spans) = compress_executable_group_with_limits(
            &group,
            &mut cache_res_id,
            SpillTarget::Cache(&cache_root),
            &mut cache_bytes,
            &phase,
            test_limits,
        )
        .unwrap();
        assert_eq!(cache_bytes, serial_bytes);
        assert_eq!(cache_end, serial_end);
        assert_eq!(cache_spans, serial_spans);
        assert_eq!(
            std::fs::read_dir(&incoming).unwrap().count(),
            0,
            "all cache spill files must be cleaned up after compression"
        );
        let _ = std::fs::remove_dir_all(&work);
    }

    #[test]
    fn publish_executable_groups_to_cache_and_directory_dedup_and_clean_up() {
        use crate::core::cache::Root;
        use crate::core::protection::{self, Selection};
        use crate::runtime_core::Publisher;
        use ring::signature::KeyPair;

        let work = scratch("exec-publish-cache-dir");
        let inputs = work.join("inputs");
        std::fs::create_dir_all(&inputs).unwrap();
        let mut cubins: Vec<(PathBuf, Vec<u8>)> = Vec::new();
        for idx in 0..8usize {
            let path = inputs.join(format!("cubin-{idx}.o"));
            let data: Vec<u8> = (0..(12 * 1024 + idx * 97))
                .map(|i| ((i.wrapping_mul(19) ^ (idx * 53)) & 0xff) as u8)
                .collect();
            std::fs::write(&path, &data).unwrap();
            cubins.push((path, data));
        }
        let graph_path = inputs.join("graph-0.bin");
        let graph_data = vec![0x42u8; 8192];
        std::fs::write(&graph_path, &graph_data).unwrap();

        let key = ring::signature::Ed25519KeyPair::from_seed_unchecked(&[9; 32]).unwrap();
        let public_key: [u8; 32] = key.public_key().as_ref().try_into().unwrap();
        let core_id = [77u8; 32];
        let deployment_id = "sm121-tp2";
        let build_request = |break_cubin_idx: Option<usize>| -> PublishRequest {
            let make_resources = || {
                let mut items: Vec<PublishResource> = cubins
                    .iter()
                    .enumerate()
                    .map(|(idx, (path, data))| PublishResource {
                        kind: wire::ExecutableKind::Cubin,
                        path: if break_cubin_idx == Some(idx) {
                            work.join("missing.o")
                        } else {
                            path.clone()
                        },
                        nbytes: data.len() as u64,
                    })
                    .collect();
                items.push(PublishResource {
                    kind: wire::ExecutableKind::Graph,
                    path: graph_path.clone(),
                    nbytes: graph_data.len() as u64,
                });
                items
            };
            let make_rank = |number: u32| wire::RankBody {
                deployment_id: deployment_id.into(),
                rank: number,
                context: Some(crate::runtime_core::wire::Context::default()),
                allocations: vec![wire::Allocation {
                    name: "storage".into(),
                    nbytes: 1,
                    alignment: 256,
                    address: Some(0x1000),
                    memory: 0,
                    sizing: None,
                    relocations: vec![],
                }],
                modules: (0..cubins.len())
                    .map(|idx| wire::Module {
                        name: format!("kernel-{idx}"),
                        cubin: idx as u32,
                        globals: vec![],
                    })
                    .collect(),
                functions: vec![wire::Function {
                    module: "kernel-0".into(),
                    symbol: "decode".into(),
                    parameter_sizes: vec![],
                    attributes: vec![],
                }],
                graphs: vec![wire::Graph {
                    name: "decode".into(),
                    resource: cubins.len() as u32,
                    node_count: 1,
                    edge_count: 0,
                    functions: vec![0],
                    ..Default::default()
                }],
                ..Default::default()
            };
            PublishRequest {
                core: wire::CoreBody {
                    format_version: schema::FORMAT_VERSION,
                    core_id: core_id.to_vec(),
                    model_identity: "model".into(),
                    hardware_identity: "sm121".into(),
                    publisher: Some(wire::PublisherMetadata {
                        namespace: "example".into(),
                        official_source: "https://huggingface.co/example/model".into(),
                        development: false,
                        license_name: String::new(),
                        license_link: String::new(),
                        ranks: 2,
                    }),
                    frontend: Some(crate::runtime_core::wire::FrontendSettings::default()),
                    sampling_defaults: Some(
                        crate::runtime_core::wire::DefaultSamplingParameters::default(),
                    ),
                    payloads: vec![],
                    assets: vec![],
                    deployments: vec![],
                    adapter: None,
                },
                payloads: vec![],
                deployments: vec![PublishDeployment {
                    body: wire::DeploymentBody {
                        deployment_id: deployment_id.into(),
                        architecture: vec![12, 1],
                        tensor_parallel: 2,
                        contract: Some(crate::runtime_core::wire::ServingContract::default()),
                        ..Default::default()
                    },
                    ranks: (0..2)
                        .map(|number| PublishRank {
                            body: make_rank(number),
                            payloads: vec![],
                            resources: make_resources(),
                        })
                        .collect(),
                    payloads: vec![],
                }],
                core_id,
                public_key,
                accepted: "example".into(),
                no_weights: false,
            }
        };

        let publisher = Publisher {
            name: "Example".into(),
            namespace: "example".into(),
            public_key,
            development: false,
        };
        let verify_opened = |directory: &Path| {
            let metadata = crate::core::reader::Metadata::open(directory).unwrap();
            let verified = protection::verify(
                &metadata.envelope,
                std::slice::from_ref(&publisher),
                Selection::Deployment {
                    deployment: 0,
                    rank: None,
                },
            )
            .unwrap();
            let authorized = verified.authorize("example").unwrap();
            let ranks = authorized.verified().ranks();
            assert_eq!(ranks.len(), 2);
            for rank in ranks {
                assert_eq!(rank.resources.len(), cubins.len() + 1);
                for (idx, (_, expected)) in cubins.iter().enumerate() {
                    let resource = &rank.resources[idx];
                    let stored = resource.stored.as_ref().unwrap();
                    let files = metadata
                        .payloads(authorized.verified().catalog(), [stored.payload_id.as_slice()])
                        .unwrap();
                    files.verify().unwrap();
                    let mut bytes = vec![0u8; stored.nbytes as usize];
                    files
                        .get(&stored.payload_id)
                        .unwrap()
                        .read_at(stored.offset, &mut bytes)
                        .unwrap();
                    assert_eq!(
                        authorized.open_resource(resource, &bytes).unwrap(),
                        expected.as_slice()
                    );
                }
                let graph_res = &rank.resources[cubins.len()];
                let stored = graph_res.stored.as_ref().unwrap();
                let files = metadata
                    .payloads(authorized.verified().catalog(), [stored.payload_id.as_slice()])
                    .unwrap();
                files.verify().unwrap();
                let mut bytes = vec![0u8; stored.nbytes as usize];
                files
                    .get(&stored.payload_id)
                    .unwrap()
                    .read_at(stored.offset, &mut bytes)
                    .unwrap();
                assert_eq!(
                    authorized.open_resource(graph_res, &bytes).unwrap(),
                    graph_data.as_slice()
                );
            }
        };

        let request = build_request(None);

        // 1. Directory destination: multi-cubin parallel compression, cross-rank dedup,
        // full round-trip verification, and zero leftover temp files.
        let dir_out = work.join("dir-out");
        std::fs::create_dir_all(&dir_out).unwrap();
        let dir_pub = publish(&request, &key, Destination::Directory(&dir_out)).unwrap();
        assert_eq!(dir_pub.payloads.len(), 2);
        verify_opened(&dir_out);
        for entry in std::fs::read_dir(&dir_out).unwrap() {
            let name = entry.unwrap().file_name().to_string_lossy().into_owned();
            assert!(
                !name.starts_with(".sealing-") && !name.starts_with(".compress-"),
                "leaked temp {name}"
            );
        }

        // 2. Directory destination refuses to overwrite an existing companion file
        // (without model.safetensors present, so preflight passes and publish_executable_group
        // actually exercises the companion hardlink collision and scratch cleanup).
        let collision_dir = work.join("dir-collision");
        let existing_companion = collision_dir
            .join("deployments")
            .join(deployment_id)
            .join("rank-0")
            .join("kernels.safetensors");
        std::fs::create_dir_all(existing_companion.parent().unwrap()).unwrap();
        std::fs::write(&existing_companion, b"sentinel").unwrap();
        let existing_err = publish(&request, &key, Destination::Directory(&collision_dir)).unwrap_err();
        let err_text = existing_err.to_string();
        assert!(
            err_text.contains("link executable companion")
                || err_text.contains("rename executable companion"),
            "expected companion collision inside publish_executable_group, got: {err_text}"
        );
        assert_eq!(
            std::fs::read(&existing_companion).unwrap(),
            b"sentinel",
            "pre-existing companion file must remain untouched"
        );
        for entry in std::fs::read_dir(&collision_dir).unwrap() {
            let name = entry.unwrap().file_name().to_string_lossy().into_owned();
            assert!(
                !name.starts_with(".sealing-") && !name.starts_with(".compress-"),
                "leaked temp on collision {name}"
            );
        }

        // 3. Cache destination (cold miss + warm hit): byte-identical PayloadIds to directory export.
        let cache_root_dir = work.join("cache");
        std::fs::create_dir_all(&cache_root_dir).unwrap();
        let root = Root::open(&cache_root_dir).unwrap();
        let mut staging1 = root.stage("model", "entry-1").unwrap();
        let cache_pub1 = publish(&request, &key, Destination::Cache(&root, &mut staging1)).unwrap();
        let entry1 = staging1.commit().unwrap();
        verify_opened(entry1.directory());

        let mut staging2 = root.stage("model", "entry-2").unwrap();
        let cache_pub2 = publish(&request, &key, Destination::Cache(&root, &mut staging2)).unwrap();
        let entry2 = staging2.commit().unwrap();
        verify_opened(entry2.directory());

        let dir_ids: Vec<_> = dir_pub.payloads.iter().map(|p| (p.id, p.nbytes)).collect();
        let cache_ids1: Vec<_> = cache_pub1.payloads.iter().map(|p| (p.id, p.nbytes)).collect();
        let cache_ids2: Vec<_> = cache_pub2.payloads.iter().map(|p| (p.id, p.nbytes)).collect();
        assert_eq!(cache_ids1, dir_ids);
        assert_eq!(cache_ids2, dir_ids);

        // 4. Error path (missing plaintext file) cleans up temporary scratch files.
        let err_dir = work.join("err-out");
        std::fs::create_dir_all(&err_dir).unwrap();
        let bad_request = build_request(Some(3));
        assert!(publish(&bad_request, &key, Destination::Directory(&err_dir)).is_err());
        for entry in std::fs::read_dir(&err_dir).unwrap() {
            let name = entry.unwrap().file_name().to_string_lossy().into_owned();
            assert!(
                !name.starts_with(".sealing-") && !name.starts_with(".compress-"),
                "leaked temp on error {name}"
            );
        }

        drop(entry1);
        drop(entry2);
        drop(root);
        let _ = std::fs::remove_dir_all(&work);
    }
}
