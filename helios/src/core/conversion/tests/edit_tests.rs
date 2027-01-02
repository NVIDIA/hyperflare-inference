/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * SPDX-License-Identifier: Apache-2.0
 */

use super::*;

const TEMPLATE: &str = "{{ reasoning_effort|default('xhigh') }}{%- mark -%}";
const MEDIUM: &str = "{{ reasoning_effort|default('medium') }}{%- mark -%}";

fn editable_fixture(scratch: &Scratch, key: &signature::Ed25519KeyPair) -> Fixture {
    let mut source = fixture(scratch);
    let meta = Metadata::open(&source.directory).unwrap();
    let envelope = protect::envelope(&meta.envelope).unwrap();
    let mut core = wire::CoreBody::decode(envelope.core_body.as_slice()).unwrap();
    let id = PayloadId::of(TEMPLATE.as_bytes());
    core.payloads.push(descriptor(id, TEMPLATE.as_bytes()));
    core.assets.push(wire::FrontendAsset {
        name: "chat_template".into(),
        payload: Some(wire::PayloadUse {
            slice: Some(slice(id, TEMPLATE.len() as u64)),
            role: wire::PayloadRole::Frontend as i32,
        }),
        sha256: id.as_bytes().to_vec(),
    });
    let public_key = key.public_key().as_ref().try_into().unwrap();
    source.publishers[0].public_key = public_key;
    let mut builder = protect::EnvelopeBuilder::new(
        core.encode_to_vec(),
        public_key,
        envelope.core_id.as_slice().try_into().unwrap(),
    )
    .unwrap();
    for d in envelope.deployments {
        builder.deployment(d.index, d.body).unwrap();
    }
    for r in envelope.ranks {
        builder.rank(r.deployment, r.rank, r.body).unwrap();
    }
    let manifest = builder.sign(key).unwrap();
    let mut locations = meta.locations.clone();
    locations.locations.push(wire::PayloadLocation {
        payload_id: id.as_bytes().to_vec(),
        file: String::new(),
        tensor: "frontend.chat-template".into(),
        external_repository_id: 0,
    });
    let temp = source.directory.join("replacement");
    let mut writer = Writer::new(File::create(&temp).unwrap(), container::PAYLOAD_FORMAT).unwrap();
    for name in meta.primary().tensor_names() {
        if name.starts_with(container::ALIGNMENT_PREFIX)
            || name == reader::MANIFEST
            || name == reader::LOCATIONS
            || name == reader::LEGACY_DERIVATIONS
        {
            continue;
        }
        let slice = meta.primary().tensor(name).unwrap();
        writer.add(name, slice.len(), Source::Slice(slice)).unwrap();
    }
    writer
        .add(
            reader::MANIFEST,
            manifest.len() as u64,
            Source::Bytes(manifest),
        )
        .unwrap();
    let encoded = locations.encode_to_vec();
    writer
        .add(
            reader::LOCATIONS,
            encoded.len() as u64,
            Source::Bytes(encoded),
        )
        .unwrap();
    writer
        .add(
            "frontend.chat-template",
            TEMPLATE.len() as u64,
            Source::Bytes(TEMPLATE.as_bytes().to_vec()),
        )
        .unwrap();
    writer.finish().unwrap();
    drop(meta);
    crate::core::cache::replace_sealed(&temp, &source.directory.join("model.safetensors"));
    source
}

fn key() -> signature::Ed25519KeyPair {
    let pkcs8 = signature::Ed25519KeyPair::generate_pkcs8(&SystemRandom::new()).unwrap();
    signature::Ed25519KeyPair::from_pkcs8(pkcs8.as_ref()).unwrap()
}

#[test]
fn refit_checks_owner_contents_and_keeps_graph_and_untouched_bytes() {
    check_refit(None);
}

#[test]
fn refit_shared_companion_across_two_ranks() {
    check_refit(Some(b"abcd1234"));
}

#[test]
fn refit_distinct_companions_across_two_ranks() {
    check_refit(Some(b"efgh1234"));
}

#[test]
fn refit_rejects_equal_bytes_from_different_checkpoint_ranges() {
    for peer in [b"abcd1234", b"efgh1234"] {
        let case = refit_case(Some(peer), |_, ranks| {
            let view = &mut ranks[1].prepared_weights.as_mut().unwrap().views[0];
            view.sources[0].ranges[0] = wire::TensorRange { begin: 2, end: 4 };
        });
        case.rejects("different checkpoint sources");
        let case = refit_case(Some(peer), |_, ranks| {
            for rank in ranks {
                rank.prepared_weights.as_mut().unwrap().views[0]
                    .sources
                    .clear();
            }
        });
        case.rejects("different checkpoint sources");
    }
}

#[test]
fn refit_rejects_relocated_weights_and_unsupported_catalogs() {
    let case = refit_case(None, |_, ranks| {
        ranks[0].allocations[0]
            .relocations
            .push(runtime::Relocation {
                offset: 0,
                target: Some(runtime::Reference {
                    allocation: "weights".into(),
                    offset: 0,
                }),
                kind: runtime::RelocationKind::Pointer as i32,
            });
    });
    case.rejects("overlaps a driver relocation");
    let case = refit_case(None, |_, ranks| {
        ranks[0].prepared_weights.as_mut().unwrap().version = 2;
    });
    case.rejects("unsupported prepared weight catalog version");
}

#[test]
fn refit_validates_preparation_before_and_after_the_edit() {
    let case = refit_case(None, |dep, _| {
        dep.preparation.as_mut().unwrap().version += 1;
    });
    case.rejects("unsupported preparation manifest version");
    // The edit replaces the source path, so only the first check sees this one.
    let case = refit_case(None, |dep, _| {
        dep.preparation.as_mut().unwrap().checkpoint_repository = "/tab\there/fixture".into();
    });
    let error = case
        .apply_with(
            Path::new("/tab\there/fixture"),
            b"1234",
            b"5678",
            &[2],
            &case.signing,
        )
        .unwrap_err();
    assert!(
        error.to_string().contains("checkpoint_repository"),
        "{error}"
    );
    let mut case = refit_case(None, |_, _| {});
    case.checkpoint = case.scratch.join("tab\there").join("retrained");
    case.rejects("invalid preparation checkpoint_repository");
    let mut case = refit_case(None, |_, _| {});
    case.checkpoint = case.scratch.join("   ");
    case.rejects("invalid local checkpoint name");
    let mut case = refit_case(None, |_, _| {});
    case.checkpoint = case.scratch.join(&"a".repeat(257));
    case.rejects("invalid local checkpoint name");
}

#[test]
fn refit_checks_stored_payloads_without_consumers() {
    let case = refit_case(None, |_, _| {});
    let primary = case.directory.join("model.safetensors");
    let mut bytes = fs::read(&primary).unwrap();
    let tokenizer = b"tokenizer-json";
    let at = bytes
        .windows(tokenizer.len())
        .position(|window| window == tokenizer)
        .unwrap();
    bytes[at] ^= 1;
    fs::write(&primary, bytes).unwrap();
    assert!(case.apply(b"1234", b"5678", &[2]).is_err());
    assert!(!case.output.exists());
}

struct RefitCase {
    scratch: Scratch,
    signing: signature::Ed25519KeyPair,
    publishers: [Publisher; 1],
    directory: PathBuf,
    output: PathBuf,
    checkpoint: PathBuf,
    graphs: Vec<u8>,
}

impl RefitCase {
    fn apply_with(
        &self,
        base_path: &Path,
        old: &[u8],
        new: &[u8],
        shape: &[u64],
        signer: &signature::Ed25519KeyPair,
    ) -> Result<()> {
        refit_replicated(&RefitRequest {
            source: &self.directory,
            output: &self.output,
            publishers: &self.publishers,
            key: signer,
            source_checkpoint: base_path,
            checkpoint: &self.checkpoint,
            updates: &[Bf16Update {
                name: "layer-000".into(),
                shape: shape.to_vec(),
                expected: old.to_vec(),
                replacement: new.to_vec(),
            }],
        })
    }

    fn apply(&self, old: &[u8], new: &[u8], shape: &[u64]) -> Result<()> {
        let base = self.scratch.join("fixture");
        self.apply_with(&base, old, new, shape, &self.signing)
    }

    fn rejects(&self, reason: &str) {
        let error = self.apply(b"1234", b"5678", &[2]).unwrap_err();
        assert!(error.to_string().contains(reason), "{error}");
        assert!(!self.output.exists());
    }

    fn contract(&self, directory: &Path) -> runtime::ServingContract {
        let meta = Metadata::open(directory).unwrap();
        let env = protect::envelope(&meta.envelope).unwrap();
        wire::DeploymentBody::decode(env.deployments[0].body.as_slice())
            .unwrap()
            .contract
            .unwrap()
    }
}

/// Sign a local development core whose BF16 weight is the last four payload
/// bytes. `alter` changes the deployment and rank bodies before signing.
fn refit_case(
    peer: Option<&[u8; 8]>,
    alter: impl FnOnce(&mut wire::DeploymentBody, &mut [wire::RankBody]),
) -> RefitCase {
    let scratch = Scratch::new("refit");
    let signing = key();
    let public_key = signing.public_key().as_ref().try_into().unwrap();
    let base = fixture_with_encoding(&scratch, b"abcd1234", 8, 0, false);
    let meta = Metadata::open(&base.directory).unwrap();
    let env = protect::envelope(&meta.envelope).unwrap();
    let mut core = wire::CoreBody::decode(env.core_body.as_slice()).unwrap();
    let mut dep = wire::DeploymentBody::decode(env.deployments[0].body.as_slice()).unwrap();
    let mut rank = wire::RankBody::decode(env.ranks[0].body.as_slice()).unwrap();
    let view = &mut rank.prepared_weights.as_mut().unwrap().views[0];
    view.dtype = "bfloat16".into();
    view.packing.as_mut().unwrap().format = "bfloat16".into();
    view.element_bytes = 2;
    view.shape = vec![2];
    view.nbytes = 4;
    view.offset = 4;
    view.sources[0].ranges[0].end = 2;
    if peer.is_some() {
        dep.payloads.append(&mut rank.payloads);
    }
    let mut locations = meta.locations.clone();
    let mut ranks = vec![rank];
    if let Some(bytes) = peer {
        dep.tensor_parallel = 2;
        let mut second = ranks[0].clone();
        second.rank = 1;
        second.resources[0].resource_id += 1;
        if bytes != b"abcd1234" {
            let id = PayloadId::of(bytes);
            let file = "weights/peer.safetensors";
            write_companion_file(&base.directory, file, bytes);
            second.initializers[0].source = Some(use_of(id, 8, wire::PayloadRole::Weights));
            dep.payloads.push(descriptor(id, bytes));
            locations.locations.push(wire::PayloadLocation {
                payload_id: id.as_bytes().to_vec(),
                file: file.into(),
                tensor: COMPANION_TENSOR.into(),
                external_repository_id: 0,
            });
        }
        ranks.push(second);
    }
    dep.contract = Some(runtime::ServingContract {
        model_id: "fixture".into(),
        identity: "01".repeat(32),
        served_names: vec!["alias".into()],
        model_contract: Some(runtime::ModelContract {
            version: 3,
            ..Default::default()
        }),
        ..Default::default()
    });
    dep.preparation = Some(runtime::PreparationManifest {
        version: crate::runtime_core::PREPARATION_MANIFEST_VERSION,
        recipe: "fixture".into(),
        source_identity: "test".into(),
        checkpoint_repository: scratch.join("fixture").to_str().unwrap().into(),
        local_checkpoint: true,
        reproduction_args: vec!["ignition".into(), "export".into(), "fixture".into()],
        ..Default::default()
    });
    alter(&mut dep, &mut ranks);
    let ranks: Vec<_> = ranks
        .iter()
        .map(|rank| (rank.rank, rank.encode_to_vec()))
        .collect();
    dep.ranks = ranks
        .iter()
        .map(|(rank, bytes)| wire::RankCommitment {
            rank: *rank,
            body_digest: protect::sha256(bytes).to_vec(),
        })
        .collect();
    let dep_bytes = dep.encode_to_vec();
    core.deployments[0].body_digest = protect::sha256(&dep_bytes).to_vec();
    let publisher = core.publisher.as_mut().unwrap();
    publisher.namespace = "local-development".into();
    publisher.official_source = "local-development".into();
    publisher.development = true;
    let mut builder = protect::EnvelopeBuilder::new(
        core.encode_to_vec(),
        public_key,
        core.core_id.as_slice().try_into().unwrap(),
    )
    .unwrap();
    builder.deployment(0, dep_bytes).unwrap();
    for (rank, bytes) in ranks {
        builder.rank(0, rank, bytes).unwrap();
    }
    let temp = base.directory.join("model-refit");
    let mut writer = Writer::new(File::create(&temp).unwrap(), container::PAYLOAD_FORMAT).unwrap();
    for (name, bytes) in [
        (reader::MANIFEST, builder.sign(&signing).unwrap()),
        (reader::LOCATIONS, locations.encode_to_vec()),
        (
            "frontend.tokenizer",
            tensor_bytes(meta.primary(), "frontend.tokenizer"),
        ),
    ] {
        writer
            .add(name, bytes.len() as u64, Source::Bytes(bytes))
            .unwrap();
    }
    writer.finish().unwrap();
    drop(meta);
    fs::rename(temp, base.directory.join("model.safetensors")).unwrap();
    RefitCase {
        publishers: [Publisher {
            name: "Development".into(),
            namespace: "local-development".into(),
            public_key,
            development: true,
        }],
        output: scratch.join("refitted"),
        checkpoint: scratch.join("retrained"),
        directory: base.directory,
        graphs: base.stored,
        scratch,
        signing,
    }
}

fn check_refit(peer: Option<&[u8; 8]>) {
    let case = refit_case(peer, |_, _| {});
    let (base, output) = (&case.directory, &case.output);
    let wrong = case.scratch.join("unrelated").join("fixture");
    let err = case
        .apply_with(&wrong, b"1234", b"5678", &[2], &case.signing)
        .unwrap_err();
    assert!(err.to_string().contains("base checkpoint differs"), "{err}");
    let path = case.scratch.join("fixture");
    assert!(
        case.apply_with(&path, b"1234", b"5678", &[2], &key())
            .is_err()
    );
    assert!(case.apply(b"abcd", b"5678", &[2]).is_err());
    assert!(case.apply(b"1234", b"1234", &[2]).is_err());
    assert!(case.apply(b"1234", b"5678", &[1, 2]).is_err());
    assert!(case.apply(b"1234", &[0x80, 0x7f, 0, 0], &[2]).is_err());
    assert!(!output.exists());
    case.apply(b"1234", b"5678", &[2]).unwrap();
    assert!(case.apply(b"1234", b"5678", &[2]).is_err());
    for (dir, content) in [(base, b"abcd1234"), (output, b"abcd5678")] {
        let ranks = authenticated_prepared_ranks(dir, 0, &case.publishers).unwrap();
        let payload = ranks[0].owners[0].source.unwrap().payload;
        assert_eq!(payload, PayloadId::of(content));
        if let Some(bytes) = peer {
            let mut expected = *bytes;
            expected[4..].copy_from_slice(&content[4..]);
            assert_eq!(ranks.len(), 2);
            assert_eq!(
                ranks[1].owners[0].source.unwrap().payload,
                PayloadId::of(&expected)
            );
            assert_eq!(
                dir.join("weights/peer.safetensors").exists(),
                bytes != b"abcd1234"
            );
        }
        let path = dir.join("deployments/sm120-tp1/rank-0/graphs.safetensors");
        assert_eq!(
            tensor_bytes(&Container::open(&path).unwrap(), COMPANION_TENSOR),
            case.graphs
        );
    }
    for (dir, name) in [(base, "fixture"), (output, "retrained")] {
        assert_eq!(
            crate::runtime_core::VerifiedCore::catalog_model_names(dir, &case.publishers).unwrap(),
            [name, "alias"]
        );
    }
    // Prefix records of the base model must not be found by the refitted one.
    let identity =
        |dir: &Path| crate::runtime_core::contract_offload_identity(case.contract(dir)).unwrap();
    assert_ne!(identity(base), identity(output));
}

#[test]
fn frontend_edits_preserve_payloads_and_source_and_verify_signatures() {
    let scratch = Scratch::new("edit");
    let signing = key();
    let source = editable_fixture(&scratch, &signing);
    for (suffix, template) in [("alias", None), ("both", Some(MEDIUM.as_bytes()))] {
        let before = Metadata::open(&source.directory).unwrap();
        let original = fs::read(source.directory.join("model.safetensors")).unwrap();
        let output = scratch.join(suffix);
        edit(&EditRequest {
            source: &source.directory,
            output: &output,
            publishers: &source.publishers,
            key: &signing,
            served_model_name: Some("nvidia/model"),
            chat_template: template,
        })
        .unwrap();
        let after = Metadata::open(&output).unwrap();
        let publisher = Publisher {
            name: "Development".into(),
            namespace: "local-development".into(),
            public_key: signing.public_key().as_ref().try_into().unwrap(),
            development: true,
        };
        let verified = protect::verify(
            &after.envelope,
            &[publisher],
            Selection::Deployment {
                deployment: 0,
                rank: None,
            },
        )
        .unwrap();
        assert_eq!(
            verified
                .deployment()
                .unwrap()
                .contract
                .as_ref()
                .unwrap()
                .served_names,
            ["nvidia/model"]
        );
        assert_eq!(verified.core().model_identity, "fixture");
        assert_eq!(
            fs::read(source.directory.join("model.safetensors")).unwrap(),
            original
        );
        let old_envelope = protect::envelope(&before.envelope).unwrap();
        let new_envelope = protect::envelope(&after.envelope).unwrap();
        assert_ne!(old_envelope.core_id, new_envelope.core_id);
        assert_eq!(old_envelope.ranks[0].body, new_envelope.ranks[0].body);
        let checked = Verified::open(&output, None).unwrap();
        checked.payload_files().unwrap().verify().unwrap();
        for relative in [
            "weights/layer-000.safetensors",
            "deployments/sm120-tp1/rank-0/graphs.safetensors",
        ] {
            assert_eq!(
                fs::read(source.directory.join(relative)).unwrap(),
                fs::read(output.join(relative)).unwrap()
            );
        }
        assert_eq!(
            tensor_bytes(after.primary(), "frontend.chat-template"),
            template.unwrap_or(TEMPLATE.as_bytes())
        );
        assert_eq!(
            tensor_bytes(before.primary(), "frontend.tokenizer"),
            tensor_bytes(after.primary(), "frontend.tokenizer")
        );
    }
}

#[test]
fn invalid_edits_and_untrusted_sources_leave_no_output() {
    let scratch = Scratch::new("edit-reject");
    let signing = key();
    let source = editable_fixture(&scratch, &signing);
    for (name, alias, template, trusted) in [
        ("empty", None, None, true),
        ("bad-name", Some(""), None, true),
        ("unmarked", None, Some("{{ messages }}".as_bytes()), true),
        ("syntax", None, Some("{% bad %}".as_bytes()), true),
        ("utf8", None, Some(b"\xff".as_slice()), true),
        ("untrusted", Some("name"), None, false),
    ] {
        let output = scratch.join(name);
        assert!(
            edit(&EditRequest {
                source: &source.directory,
                output: &output,
                publishers: if trusted { &source.publishers } else { &[] },
                key: &signing,
                served_model_name: alias,
                chat_template: template
            })
            .is_err()
        );
        assert!(!output.exists());
    }
}

#[test]
fn packed_weights_with_deep_tensor_names_reopen_after_install_and_unpack() {
    use crate::core::cache::{CoreSource, Root};

    let scratch = Scratch::new("packed-weight-names");
    let source = fixture(&scratch);
    let weight_id = PayloadId::of(&source.payload);
    let packed = scratch.join("packed.safetensors");
    let mut writer =
        Writer::new(File::create(&packed).unwrap(), container::PAYLOAD_FORMAT).unwrap();
    let mut locations = wire::LocationSet {
        version: schema::FORMAT_VERSION,
        ..Default::default()
    };
    let weight = "weights.model.decoder.layers.12.mlp.experts.3.gate_up_proj.weight.quantizer.block_scales.tile.0.part.1.values";
    for (name, bytes) in [
        (weight, source.payload),
        ("deployments.sm120-tp1.rank-0.graphs", source.stored),
    ] {
        locations.locations.push(wire::PayloadLocation {
            payload_id: PayloadId::of(&bytes).as_bytes().to_vec(),
            tensor: name.into(),
            ..Default::default()
        });
        writer
            .add(name, bytes.len() as u64, Source::Bytes(bytes))
            .unwrap();
    }
    for (name, bytes) in [
        (reader::MANIFEST, source.envelope),
        (reader::LOCATIONS, locations.encode_to_vec()),
    ] {
        writer
            .add(name, bytes.len() as u64, Source::Bytes(bytes))
            .unwrap();
    }
    writer.finish().unwrap();

    let open = || {
        CoreSource::open(
            &packed,
            &source.publishers,
            Selection::Deployment {
                deployment: 0,
                rank: None,
            },
        )
        .unwrap()
    };
    let cache = Root::open(scratch.join("cache")).unwrap();
    let entry = cache.install_core(open(), "model", "entry").unwrap();
    let ready = cache.verify_ready(&entry, &open());
    let directory = scratch.join("unpacked");
    let unpacked = unpack(&packed, &directory);
    assert!(
        ready.is_ok() && unpacked.is_ok(),
        "cache: {ready:?}, unpack: {unpacked:?}"
    );
    let verified = Verified::open(&directory, None).unwrap();
    verified.payload_files().unwrap().verify().unwrap();
    let installed = Metadata::open(entry.directory()).unwrap();
    let fallback = format!("companions/{weight_id}.safetensors");
    for set in [&installed.locations, &verified.locations] {
        let weight = set
            .locations
            .iter()
            .find(|loc| loc.payload_id == weight_id.as_bytes().as_slice())
            .unwrap();
        assert_eq!(weight.file, fallback);
    }
}

#[test]
fn packed_input_keeps_stored_executable_bytes() {
    let scratch = Scratch::new("edit-packed");
    let signing = key();
    let source = editable_fixture(&scratch, &signing);
    let packed = scratch.join("input.safetensors");
    pack(&source.directory, &packed).unwrap();
    let output = scratch.join("edited");
    edit(&EditRequest {
        source: &packed,
        output: &output,
        publishers: &source.publishers,
        key: &signing,
        served_model_name: Some("name"),
        chat_template: Some(MEDIUM.as_bytes()),
    })
    .unwrap();
    let verified = Verified::open(&output, None).unwrap();
    let payloads = verified.payload_files().unwrap();
    payloads.verify().unwrap();
    for expected in [&source.payload, &source.stored] {
        let stored = payloads.get(PayloadId::of(expected).as_bytes()).unwrap();
        let mut actual = vec![0; expected.len()];
        stored.read_at(0, &mut actual).unwrap();
        assert_eq!(&actual, expected);
    }
}
