// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0

//! Replace replicated BF16 owners in a local development core without a GPU.

use super::*;
use crate::{
    core::prepared_weights::{
        CATALOG_VERSION, catalog, occupied_runs, relocation_width, sorted_ranges_overlap,
    },
    runtime_core::validate_preparation_manifest,
};
use ring::{rand::SecureRandom, signature::KeyPair};

#[derive(PartialEq, Eq)]
pub struct Bf16Update {
    pub name: String,
    pub shape: Vec<u64>,
    pub expected: Vec<u8>,
    pub replacement: Vec<u8>,
}

pub struct RefitRequest<'a> {
    pub source: &'a Path,
    pub output: &'a Path,
    pub publishers: &'a [crate::runtime_core::Publisher],
    pub key: &'a ring::signature::Ed25519KeyPair,
    pub source_checkpoint: &'a Path,
    pub checkpoint: &'a Path,
    pub updates: &'a [Bf16Update],
}

fn validate_view(view: &wire::PreparedWeightView, update: &Bf16Update) -> Result<()> {
    let mut stride = 1u64;
    for (&dim, &step) in view.shape.iter().zip(&view.stride).rev() {
        // The stride of a one-element axis does not affect the layout.
        if dim == 0 || (dim > 1 && step != stride) {
            return Err(invalid("refit requires contiguous weight rows"));
        }
        stride = stride
            .checked_mul(dim)
            .ok_or_else(|| invalid("refit shape overflow"))?;
    }
    if view.dtype != "bfloat16"
        || view.element_bytes != 2
        || view.shape != update.shape
        || view.shape.len() != view.stride.len()
        || stride.checked_mul(2) != Some(view.nbytes)
        || view.nbytes != update.expected.len() as u64
        || update.expected.len() != update.replacement.len()
        || !view.padding.is_empty()
        || view.packing.as_ref()
            != Some(&wire::PackingParameters {
                format: "bfloat16".into(),
                ..Default::default()
            })
        || update
            .replacement
            .chunks_exact(2)
            .any(|b| u16::from_le_bytes([b[0], b[1]]) & 0x7f80 == 0x7f80)
    {
        return Err(invalid(format!(
            "invalid BF16 replacement for {}",
            view.name
        )));
    }
    Ok(())
}

/// The loader rewrites relocated bytes after it fills an allocation, so a
/// replacement there would not reach the model.
fn reject_relocations(body: &wire::RankBody, view: &wire::PreparedWeightView) -> Result<()> {
    let allocation = usize::try_from(view.allocation)
        .ok()
        .and_then(|index| body.allocations.get(index))
        .ok_or_else(|| invalid("prepared weight allocation is out of range"))?;
    let view_end = add_bytes(view.offset, view.nbytes)?;
    for relocation in &allocation.relocations {
        let end = add_bytes(relocation.offset, relocation_width(relocation.kind)?)?;
        if relocation.offset < view_end && end > view.offset {
            return Err(invalid(format!(
                "refit weight {} overlaps a driver relocation",
                view.name
            )));
        }
    }
    Ok(())
}

/// Whether an owner reads any of `[start, end)` in a payload. A strided owner
/// does not own the holes between its runs.
fn occupies(owner: &PreparedOwner, payload: PayloadId, start: u64, end: u64) -> Result<bool> {
    let mut runs = None;
    for segment in owner.segments.iter().filter(|s| s.payload == payload) {
        let begin = segment.offset.max(start);
        let stop = add_bytes(segment.offset, segment.nbytes)?.min(end);
        if begin >= stop {
            continue;
        }
        if runs.is_none() {
            runs = Some(occupied_runs(
                &owner.name,
                u64::from(owner.element_bytes),
                &owner.shape,
                &owner.stride,
            )?);
        }
        let first = add_bytes(segment.owner_offset, begin - segment.offset)?;
        let last = add_bytes(first, stop - begin)?;
        if sorted_ranges_overlap(runs.as_deref().unwrap_or_default(), 0, first, last) {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Equal bytes do not prove that ranks hold the same weight: two shards can
/// match by value. Compare the signed checkpoint sources of every rank.
fn validate_replicas(ranks: &[PreparedRank], updates: &[Bf16Update]) -> Result<()> {
    if ranks.len() < 2 {
        return Ok(());
    }
    for update in updates {
        let mut sources = ranks.iter().map(|rank| {
            rank.owners
                .iter()
                .find(|owner| owner.name == update.name)
                .map(|owner| owner.sources.as_slice())
                .filter(|sources| !sources.is_empty())
        });
        let first = sources.next().flatten();
        if first.is_none() || sources.any(|other| other != first) {
            return Err(invalid(format!(
                "refit weight {} has different checkpoint sources across ranks",
                update.name
            )));
        }
    }
    Ok(())
}

#[derive(PartialEq, Eq)]
struct Patch<'a> {
    start: u64,
    end: u64,
    update: &'a Bf16Update,
}

fn plan<'a>(
    body: &wire::RankBody,
    rank: &PreparedRank,
    updates: &'a [Bf16Update],
) -> Result<(PayloadId, Vec<Patch<'a>>)> {
    let catalog =
        catalog(body)?.ok_or_else(|| invalid("refit requires a prepared weight catalog"))?;
    if catalog.version != CATALOG_VERSION {
        return Err(invalid("unsupported prepared weight catalog version"));
    }
    let mut patches = Vec::new();
    let mut payload = None;
    for update in updates {
        let mut matches = catalog
            .views
            .iter()
            .enumerate()
            .filter(|(_, v)| v.name == update.name);
        let (i, view) = matches
            .next()
            .ok_or_else(|| invalid(format!("missing weight {}", update.name)))?;
        if matches.next().is_some() {
            return Err(invalid("ambiguous weight name"));
        }
        validate_view(view, update)?;
        reject_relocations(body, view)?;
        let owner = rank
            .owners
            .get(i)
            .filter(|owner| owner.name == view.name)
            .ok_or_else(|| invalid("prepared owner does not match the weight catalog"))?;
        let src = owner
            .source
            .ok_or_else(|| invalid("refit requires a single contiguous initializer range"))?;
        if payload
            .replace(src.payload)
            .is_some_and(|p| p != src.payload)
        {
            return Err(invalid(
                "replicated edits must share one weight payload per rank",
            ));
        }
        let end = add_bytes(src.offset, src.nbytes)?;
        for (j, other) in rank.owners.iter().enumerate() {
            if i != j && occupies(other, src.payload, src.offset, end)? {
                return Err(invalid("refit would alter an aliased weight"));
            }
        }
        let mut uses = 0;
        body.try_visit_payload_uses(|usage| -> Result<()> {
            if let Some(s) = usage.slice()
                && s.payload_id == src.payload.as_bytes()
                && s.offset < end
                && add_bytes(s.offset, s.nbytes)? > src.offset
            {
                if !matches!(usage, schema::RankPayloadUse::Initializer(_, Some(u))
                             if u.role == wire::PayloadRole::Weights as i32)
                {
                    return Err(invalid("refit intersects a non-weight consumer"));
                }
                uses += 1;
            }
            Ok(())
        })?;
        if uses != 1 {
            return Err(invalid(
                "refit requires one exclusive initializer per updated range",
            ));
        }
        patches.push(Patch {
            start: src.offset,
            end,
            update,
        });
    }
    patches.sort_by_key(|p| p.start);
    if patches.windows(2).any(|p| p[0].end > p[1].start) {
        return Err(invalid("duplicate or overlapping refit weights"));
    }
    Ok((
        payload.ok_or_else(|| invalid("no weight updates"))?,
        patches,
    ))
}

/// Return the file of a payload that is its companion's only tensor. The refit
/// replaces whole files, so a sibling tensor would be missing from the output.
fn standalone_companion(
    root: &Path,
    locations: &wire::LocationSet,
    id: PayloadId,
) -> Result<String> {
    let loc = locations
        .locations
        .iter()
        .find(|l| l.payload_id == id.as_bytes())
        .ok_or_else(|| invalid("missing weight companion"))?;
    let shared = locations
        .locations
        .iter()
        .any(|l| l.file == loc.file && l.payload_id != loc.payload_id);
    if loc.file.is_empty() || loc.tensor != COMPANION_TENSOR || shared {
        return Err(invalid("refit requires standalone weight companions"));
    }
    container::validate_relative_path(&loc.file)?;
    let (_, file) = container::open_relative(root, &loc.file)?;
    if container::Container::open_pinned(file)?
        .tensor_names()
        .any(|name| name != COMPANION_TENSOR && !name.starts_with(container::ALIGNMENT_PREFIX))
    {
        return Err(invalid("refit requires standalone weight companions"));
    }
    Ok(loc.file.clone())
}

fn rewrite_payload(
    source: &container::Slice,
    expected_id: PayloadId,
    patches: &[Patch<'_>],
    path: &Path,
) -> Result<PayloadId> {
    fs::create_dir_all(path.parent().unwrap())
        .map_err(|e| invalid(format!("create refit directory: {e}")))?;
    let file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(|e| invalid(format!("create refit payload: {e}")))?;
    let mut input = ring::digest::Context::new(&ring::digest::SHA256);
    let mut output = ring::digest::Context::new(&ring::digest::SHA256);
    let mut writer = Writer::new(file, container::PAYLOAD_FORMAT)?;
    writer.add(
        COMPANION_TENSOR,
        source.len(),
        Source::Reader(Box::new(|offset, bytes| {
            source.read_at(offset, bytes)?;
            input.update(bytes);
            let end = add_bytes(offset, bytes.len() as u64)?;
            for p in patches {
                let a = offset.max(p.start);
                let b = end.min(p.end);
                if a >= b {
                    continue;
                }
                let dst = &mut bytes[(a - offset) as usize..(b - offset) as usize];
                let span = (a - p.start) as usize..(b - p.start) as usize;
                if *dst != p.update.expected[span.clone()] {
                    return Err(invalid(format!(
                        "prepared weight differs from expected bytes: {}",
                        p.update.name
                    )));
                }
                dst.copy_from_slice(&p.update.replacement[span]);
            }
            output.update(bytes);
            Ok(())
        })),
    )?;
    writer.finish()?;
    if PayloadId::from_digest(input.finish()) != expected_id {
        return Err(invalid("source weight payload changed during refit"));
    }
    Ok(PayloadId::from_digest(output.finish()))
}

// All ranks can refer to a single content-addressed companion. Only ordinary
// weight initializers can follow a refit; reject any other use before writing.
fn validate_consumers(
    body: &wire::RankBody,
    own: PayloadId,
    planned: &BTreeMap<PayloadId, Vec<Patch<'_>>>,
) -> Result<()> {
    body.try_visit_payload_uses(|usage| {
        if let Some(slice) = usage.slice() {
            let id = payload_id_from_bytes(&slice.payload_id)?;
            if planned.contains_key(&id)
                && (id != own
                    || !matches!(usage, schema::RankPayloadUse::Initializer(_, Some(u))
                        if u.role == wire::PayloadRole::Weights as i32))
            {
                return Err(invalid(
                    "refit companion has an unsupported payload consumer",
                ));
            }
        }
        Ok(())
    })
}

/// Validate both cores with the same development publisher. The signed owner
/// catalog fixes the layout; every replica must contain the expected old bytes.
pub fn refit_replicated(request: &RefitRequest<'_>) -> Result<()> {
    if request.output.exists() || !request.source.is_dir() || !request.checkpoint.is_absolute() {
        return Err(invalid(
            "refit requires a directory source, absolute checkpoint and unused destination",
        ));
    }
    let source_root = request
        .source
        .canonicalize()
        .map_err(|e| invalid(format!("resolve source: {e}")))?;
    let parent = request
        .output
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let parent = parent
        .canonicalize()
        .map_err(|e| invalid(format!("resolve destination parent: {e}")))?;
    if parent.starts_with(&source_root) || request.output.file_name().is_none() {
        return Err(invalid("refit destination must be outside the source core"));
    }
    let verified = Verified::open(request.source, None)?;
    let metadata = &verified.metadata;
    let selection = protection::Selection::Deployment {
        deployment: 0,
        rank: None,
    };
    let auth = protection::verify_metadata(metadata, request.publishers, selection)?;
    let env = protection::envelope(&metadata.envelope)?;
    let public_key: [u8; 32] = request
        .key
        .public_key()
        .as_ref()
        .try_into()
        .map_err(|_| invalid("invalid development signing key"))?;
    let mut core =
        wire::CoreBody::decode(env.core_body.as_slice()).map_err(|e| invalid(e.to_string()))?;
    if env.signer != protection::fingerprint(&public_key)
        || env.deployments.len() != 1
        || !core
            .publisher
            .as_ref()
            .is_some_and(|p| p.development && p.namespace == "local-development")
        || !metadata.locations.external_repositories.is_empty()
    {
        return Err(invalid(
            "refit requires a single local deployment signed by the active development key",
        ));
    }
    let mut deployment = auth
        .deployment()
        .cloned()
        .ok_or_else(|| invalid("missing deployment"))?;
    let prep = deployment
        .preparation
        .as_mut()
        .filter(|p| p.local_checkpoint)
        .ok_or_else(|| invalid("refit requires local checkpoint provenance"))?;
    validate_preparation_manifest(prep)?;
    // The same replicated tensors can appear in cores with different backbones.
    // Bind the recipe's base checkpoint to the authenticated preparation record.
    if !request.source_checkpoint.is_absolute()
        || Path::new(&prep.checkpoint_repository) != request.source_checkpoint
        || request
            .source_checkpoint
            .file_name()
            .and_then(|name| name.to_str())
            != Some(core.model_identity.as_str())
    {
        return Err(invalid(
            "refit base checkpoint differs from signed preparation",
        ));
    }
    let identity = request
        .checkpoint
        .file_name()
        .and_then(|v| v.to_str())
        .ok_or_else(|| invalid("invalid local checkpoint name"))?;
    if identity.trim().is_empty() || identity.len() > 256 {
        return Err(invalid("invalid local checkpoint name"));
    }
    if prep.reproduction_args.get(2) != Some(&core.model_identity)
        || identity == core.model_identity
    {
        return Err(invalid(
            "refit requires a distinct checkpoint with explicit reproduction arguments",
        ));
    }
    prep.checkpoint_repository = request
        .checkpoint
        .to_str()
        .ok_or_else(|| invalid("invalid checkpoint path"))?
        .into();
    prep.reproduction_args[2] = identity.into();
    validate_preparation_manifest(prep)?;
    core.model_identity = identity.into();
    let mut id = [0u8; 32];
    ring::rand::SystemRandom::new()
        .fill(&mut id)
        .map_err(|_| invalid("generate core identity"))?;
    let contract = deployment
        .contract
        .as_mut()
        .ok_or_else(|| invalid("refit requires a serving contract"))?;
    contract.model_id = identity.into();
    // Prefix records are stored under this identity. State computed with the
    // old weights must not be restored into the refitted model.
    contract.identity = id.iter().map(|byte| format!("{byte:02x}")).collect();
    let owners = prepared_rank_owners(
        auth.ranks(),
        reader::PayloadFiles::from_slices(BTreeMap::new()),
    )?;
    let mut locations = metadata.locations.clone();
    let mut planned = BTreeMap::new();
    let mut rank_payloads = Vec::new();
    for (rank, prepared) in auth.ranks().iter().zip(&owners) {
        let (old, patches) = plan(rank, prepared, request.updates)?;
        if let Some(prior) = planned.get(&old) {
            if prior != &patches {
                return Err(invalid("shared refit companion has different rank edits"));
            }
        } else {
            planned.insert(old, patches);
        }
        rank_payloads.push(old);
    }
    validate_replicas(&owners, request.updates)?;
    for (rank, &own) in auth.ranks().iter().zip(&rank_payloads) {
        validate_consumers(rank, own, &planned)?;
    }
    let mut reserved: BTreeSet<_> = core.payloads.iter().map(|d| d.id.clone()).collect();
    for asset in &core.assets {
        if let Some(slice) = asset.payload.as_ref().and_then(|u| u.slice.as_ref()) {
            reserved.insert(slice.payload_id.clone());
        }
    }
    if let Some(engram) = &deployment.engram {
        reserved.extend(engram_payload_ids(engram));
    }
    let root = metadata.path.parent().unwrap_or(Path::new("."));
    let mut companions = BTreeMap::new();
    for &old in planned.keys() {
        if reserved.contains(old.as_bytes().as_slice()) {
            return Err(invalid("refit companion is also a core or engram payload"));
        }
        companions.insert(old, standalone_companion(root, &locations, old)?);
    }
    let mut occupied: BTreeSet<_> = locations
        .locations
        .iter()
        .map(|l| l.payload_id.clone())
        .collect();
    occupied.extend(reserved);
    occupied.extend(deployment.payloads.iter().map(|d| d.id.clone()));
    for rank in auth.ranks() {
        occupied.extend(rank.payloads.iter().map(|d| d.id.clone()));
    }
    let mut replacements = BTreeMap::new();
    let mut written = BTreeSet::new();
    let staging = unique_staging(request.output, "refit")?;
    fs::create_dir(&staging).map_err(|e| invalid(format!("create refit staging: {e}")))?;
    let _guard = TempDirectory(staging.clone());
    let mut bodies = Vec::new();
    for (&old, patches) in &planned {
        let file = &companions[&old];
        let opened = verified
            .metadata
            .payloads(&verified.catalog, [old.as_bytes().as_slice()])?;
        let src = opened.get(old.as_bytes())?;
        let new = rewrite_payload(src, old, patches, &staging.join(file))?;
        if !occupied.insert(new.as_bytes().to_vec()) {
            return Err(invalid(
                "refitted payload collides with an existing companion",
            ));
        }
        written.insert(file.clone());
        replacements.insert(old.as_bytes().to_vec(), new.as_bytes().to_vec());
    }
    let replace = |id: &mut Vec<u8>| {
        if let Some(new) = replacements.get(id) {
            id.clone_from(new);
        }
    };
    for loc in &mut locations.locations {
        replace(&mut loc.payload_id);
    }
    for desc in &mut deployment.payloads {
        replace(&mut desc.id);
    }
    for rank in auth.ranks() {
        let mut body = rank.clone();
        for desc in &mut body.payloads {
            replace(&mut desc.id);
        }
        for init in &mut body.initializers {
            if let Some(s) = init.source.as_mut().and_then(|u| u.slice.as_mut()) {
                replace(&mut s.payload_id);
            }
        }
        let encoded = body.encode_to_vec();
        let commitment = deployment
            .ranks
            .iter_mut()
            .find(|r| r.rank == rank.rank)
            .ok_or_else(|| invalid("missing rank commitment"))?;
        commitment.body_digest = protection::sha256(&encoded).to_vec();
        bodies.push((rank.rank, encoded));
    }
    schema::validate_locations(&locations)?;
    core.core_id = id.to_vec();
    let encoded = deployment.encode_to_vec();
    core.deployments[0].body_digest = protection::sha256(&encoded).to_vec();
    let mut builder = protection::EnvelopeBuilder::new(core.encode_to_vec(), public_key, id)?;
    builder.deployment(0, encoded)?;
    for (rank, bytes) in bodies {
        builder.rank(0, rank, bytes)?;
    }
    let signed = builder.sign_envelope(request.key)?;
    edit::write_edited_directory(metadata, &locations, signed, &staging, None, None, &written)?;
    drop(verified);
    {
        let staged = Verified::open(&staging, None)?;
        protection::verify_metadata(&staged.metadata, request.publishers, selection)?;
        // The output keeps every source location, including payloads that no
        // consumer names, so check them all.
        verify_located_payloads(&staged, &StartupProgress::stderr_rows())?;
    }
    crate::core::cache::synchronize(&staging)?;
    crate::core::cache::rename_noreplace(&staging, request.output)
        .map_err(|e| invalid(format!("install refitted directory: {e}")))?;
    sync_parent(request.output)
}

/// Verify every payload in the stored location set, including unconsumed
/// payloads, opening at most one companion file per worker so multi-rank and
/// LCM-atom cores do not exhaust open file descriptors.
fn verify_located_payloads(staged: &Verified, progress: &StartupProgress) -> Result<()> {
    let mut by_file: BTreeMap<&str, Vec<&[u8]>> = BTreeMap::new();
    let mut seen = BTreeSet::new();
    let mut total = 0u64;
    for location in &staged.metadata.locations.locations {
        let id = location.payload_id.as_slice();
        if seen.insert(id) {
            total = add_bytes(total, staged.catalog.length(id)?)?;
            by_file.entry(location.file.as_str()).or_default().push(id);
        }
    }
    let phase = progress.phase("Verify stored data", Some(total));
    let groups: Vec<Vec<&[u8]>> = by_file.into_values().collect();
    if groups.is_empty() {
        phase.finish("0 source bytes verified");
        return Ok(());
    }
    let verify_group = |ids: &[&[u8]]| -> Result<()> {
        let files = staged
            .metadata
            .payloads(&staged.catalog, ids.iter().copied())?;
        files.verify_with_progress(&|bytes| {
            phase.advance_bytes(bytes);
            phase.check_cancelled()
        })
    };
    let workers = std::thread::available_parallelism()
        .map_or(1, |count| count.get())
        .min(8)
        .min(groups.len())
        .max(1);
    if workers <= 1 {
        for group in &groups {
            verify_group(group)?;
        }
        phase.finish(format!("{total} source bytes verified"));
        return Ok(());
    }
    use std::sync::{
        Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    };
    let cursor = AtomicUsize::new(0);
    let failed = AtomicBool::new(false);
    let results: Mutex<Vec<Option<Result<()>>>> =
        Mutex::new((0..groups.len()).map(|_| None).collect());
    let mut spawn_error = None;
    std::thread::scope(|scope| {
        for _ in 0..workers {
            let worker = std::thread::Builder::new().spawn_scoped(scope, || {
                loop {
                    if failed.load(Ordering::Acquire) {
                        break;
                    }
                    let index = cursor.fetch_add(1, Ordering::Relaxed);
                    let Some(group) = groups.get(index) else {
                        break;
                    };
                    let outcome = verify_group(group);
                    if outcome.is_err() {
                        failed.store(true, Ordering::Release);
                    }
                    results.lock().expect("located payload verification mutex")[index] =
                        Some(outcome);
                }
            });
            if let Err(error) = worker {
                failed.store(true, Ordering::Release);
                spawn_error = Some(error);
                break;
            }
        }
    });
    if let Some(error) = spawn_error {
        return Err(invalid(format!("spawn payload verifier: {error}")));
    }
    for outcome in results
        .into_inner()
        .expect("located payload verification mutex")
    {
        if let Some(Err(err)) = outcome {
            return Err(err);
        }
    }
    phase.finish(format!("{total} source bytes verified"));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn companions_with_sibling_tensors_are_rejected_before_staging() {
        let root =
            std::env::temp_dir().join(format!("helios-refit-sibling-{}", std::process::id()));
        fs::create_dir(&root).unwrap();
        let _guard = TempDirectory(root.clone());
        let location = |bytes: &[u8], file: &str, tensor: &str| wire::PayloadLocation {
            payload_id: PayloadId::of(bytes).as_bytes().to_vec(),
            file: file.into(),
            tensor: tensor.into(),
            external_repository_id: 0,
        };
        for (file, tensors) in [
            ("alone.safetensors", &[(COMPANION_TENSOR, b"1234")][..]),
            (
                "pair.safetensors",
                &[(COMPANION_TENSOR, b"1234"), ("sibling", b"5678")][..],
            ),
        ] {
            let output = fs::File::create(root.join(file)).unwrap();
            let mut writer = Writer::new(output, container::PAYLOAD_FORMAT).unwrap();
            for (name, bytes) in tensors {
                writer
                    .add(name, bytes.len() as u64, Source::Bytes(bytes.to_vec()))
                    .unwrap();
            }
            writer.finish().unwrap();
        }
        let id = PayloadId::of(b"1234");
        let set = |file: &str| wire::LocationSet {
            version: schema::FORMAT_VERSION,
            locations: vec![location(b"1234", file, COMPANION_TENSOR)],
            ..Default::default()
        };
        let alone = set("alone.safetensors");
        assert_eq!(
            standalone_companion(&root, &alone, id).unwrap(),
            "alone.safetensors"
        );
        // The container holds a tensor that no location names.
        assert!(standalone_companion(&root, &set("pair.safetensors"), id).is_err());
        // Another payload is located in the same file.
        let mut listed = alone;
        listed
            .locations
            .push(location(b"5678", "alone.safetensors", "sibling"));
        schema::validate_locations(&listed).unwrap();
        assert!(standalone_companion(&root, &listed, id).is_err());
    }

    #[test]
    fn plan_rejects_missing_duplicate_and_aliased_owners() {
        let id = PayloadId::of(b"1234");
        let view = wire::PreparedWeightView {
            name: "projection".into(),
            dtype: "bfloat16".into(),
            element_bytes: 2,
            shape: vec![2],
            stride: vec![1],
            nbytes: 4,
            packing: Some(wire::PackingParameters {
                format: "bfloat16".into(),
                ..Default::default()
            }),
            ..Default::default()
        };
        let mut body = wire::RankBody::default();
        body.allocations.push(wire::Allocation {
            name: "table".into(),
            nbytes: 16,
            ..Default::default()
        });
        body.prepared_weights = Some(wire::PreparedWeightCatalog {
            version: CATALOG_VERSION,
            views: vec![view],
            ..Default::default()
        });
        let mut init = wire::Initializer::default();
        init.source = Some(wire::PayloadUse {
            role: wire::PayloadRole::Weights as i32,
            slice: Some(wire::PayloadSlice {
                payload_id: id.as_bytes().to_vec(),
                offset: 0,
                nbytes: 4,
            }),
        });
        body.initializers.push(init);
        let owner = PreparedOwner {
            name: "projection".into(),
            group: String::new(),
            allocation: "table".into(),
            allocation_offset: 0,
            nbytes: 4,
            element_bytes: 2,
            shape: vec![2],
            stride: vec![1],
            packing: None,
            statistics_domain: String::new(),
            padding: vec![],
            sources: vec![],
            source: Some(OwnerSource {
                payload: id,
                offset: 0,
                nbytes: 4,
            }),
            segments: vec![OwnerSegment {
                owner_offset: 0,
                payload: id,
                offset: 0,
                nbytes: 4,
            }],
        };
        let mut rank = PreparedRank {
            rank: 0,
            owners: vec![owner.clone()],
            payloads: BTreeMap::new(),
        };
        let update = |name: &str| Bf16Update {
            name: name.into(),
            shape: vec![2],
            expected: b"1234".to_vec(),
            replacement: b"5678".to_vec(),
        };
        assert!(plan(&body, &rank, &[update("projection")]).is_ok());
        assert!(plan(&body, &rank, &[update("missing")]).is_err());
        assert!(plan(&body, &rank, &[update("projection"), update("projection")]).is_err());
        let planned = BTreeMap::from([(id, Vec::new())]);
        validate_consumers(&body, id, &planned).unwrap();
        assert!(validate_consumers(&body, PayloadId::of(b"other"), &planned).is_err());
        let mut shared = body.clone();
        let mut source = shared.initializers[0].source.clone().unwrap();
        source.slice.as_mut().unwrap().offset = 4;
        shared.strided_initializers.push(wire::StridedInitializer {
            source: Some(source),
            ..Default::default()
        });
        assert!(validate_consumers(&shared, id, &planned).is_err());

        let mut unsupported = body.clone();
        unsupported.prepared_weights.as_mut().unwrap().version = CATALOG_VERSION + 1;
        assert!(plan(&unsupported, &rank, &[update("projection")]).is_err());
        // A pointer relocation covers eight bytes from its offset. The weight is at [8, 12).
        for (offset, rejected) in [(0, false), (4, true), (11, true), (12, false)] {
            let mut relocated = body.clone();
            relocated.prepared_weights.as_mut().unwrap().views[0].offset = 8;
            relocated.allocations[0]
                .relocations
                .push(runtime::Relocation {
                    offset,
                    target: None,
                    kind: runtime::RelocationKind::Pointer as i32,
                });
            assert_eq!(
                plan(&relocated, &rank, &[update("projection")]).is_err(),
                rejected,
                "relocation at {offset}"
            );
        }

        rank.owners.push(PreparedOwner {
            name: "alias".into(),
            ..owner
        });
        assert!(plan(&body, &rank, &[update("projection")]).is_err());
    }

    #[test]
    fn layouts_use_the_bytes_that_elements_occupy() {
        let view = |shape: &[u64], stride: &[u64]| wire::PreparedWeightView {
            dtype: "bfloat16".into(),
            element_bytes: 2,
            shape: shape.to_vec(),
            stride: stride.to_vec(),
            nbytes: 8,
            packing: Some(wire::PackingParameters {
                format: "bfloat16".into(),
                ..Default::default()
            }),
            ..Default::default()
        };
        for (shape, stride, contiguous) in [
            (&[1, 4][..], &[8, 1][..], true),
            (&[2, 2], &[2, 1], true),
            (&[2, 2], &[1, 2], false),
            (&[2, 2], &[4, 1], false),
        ] {
            let update = Bf16Update {
                name: String::new(),
                shape: shape.to_vec(),
                expected: vec![0; 8],
                replacement: vec![0; 8],
            };
            assert_eq!(
                validate_view(&view(shape, stride), &update).is_ok(),
                contiguous,
                "{shape:?} {stride:?}"
            );
        }
        let mut tiled = view(&[2, 2], &[2, 1]);
        tiled.packing.as_mut().unwrap().block_size = 32;
        assert!(
            validate_view(
                &tiled,
                &Bf16Update {
                    name: String::new(),
                    shape: vec![2, 2],
                    expected: vec![0; 8],
                    replacement: vec![0; 8],
                },
            )
            .is_err()
        );

        // Two BF16 values at stride two occupy [0, 2) and [4, 6), stored at offset 16.
        let id = PayloadId::of(b"payload");
        let strided = PreparedOwner {
            name: "strided".into(),
            group: String::new(),
            allocation: "table".into(),
            allocation_offset: 0,
            nbytes: 6,
            element_bytes: 2,
            shape: vec![2],
            stride: vec![2],
            packing: None,
            statistics_domain: String::new(),
            padding: vec![],
            sources: vec![],
            source: None,
            segments: vec![OwnerSegment {
                owner_offset: 0,
                payload: id,
                offset: 16,
                nbytes: 6,
            }],
        };
        for (start, end, expected) in [
            (18, 20, false),
            (16, 18, true),
            (18, 21, true),
            (14, 16, false),
            (22, 24, false),
        ] {
            assert_eq!(
                occupies(&strided, id, start, end).unwrap(),
                expected,
                "[{start}, {end})"
            );
        }
        assert!(!occupies(&strided, PayloadId::of(b"other"), 16, 18).unwrap());
    }
}
