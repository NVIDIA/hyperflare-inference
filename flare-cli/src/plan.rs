/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Preview local serving policy using signed metadata and the launcher's isolated GPU probe.

mod display;
mod settings;
use crate::{cli::Run, config::Configuration, environment, trust};
use flare_helios::{
    core::cache::Entry,
    engram::Storage,
    runtime_core::{
        CapabilitySelection, CoreClaim, DeviceMemoryClass, SelectedDeployment, VerifiedCore,
        plan::{
            CacheEstimate, DeploymentDecision, MemoryEstimate, ServingProfile, SpeculationPlan,
        },
        policy::{self, GpuTopology, SettingSource},
    },
    startup::StartupProgress,
};
use serde::Serialize;
use settings::{PrefixCache, Source, Sources};
use std::path::Path;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const MULTI_HOST: &str = "for multi-host placement use `flare orbit run CORE --dry-run`";

#[derive(Serialize)]
struct Plan {
    model: String,
    source: Source,
    setting_sources: Sources,
    deployment_candidates: Vec<DeploymentDecision>,
    placement: &'static str,
    visible_gpu_count: usize,
    used_nvlink_clique: Option<bool>,
    prefix_cache: PrefixCache,
    effective_sleep_level: Option<u8>,
    prefill_chunk_tokens: u64,
    embedding_table_storage: &'static str,
    requested_mtp_draft_tokens: Option<usize>,
    served_model_name: Option<String>,
    deployment: Option<String>,
    mode: Option<&'static str>,
    selection_summary: Option<String>,
    tensor_parallel: u32,
    ranks: Vec<Rank>,
    host_ram_bytes: Option<flare_helios::runtime_core::MemorySnapshot>,
    max_sequence_tokens: u64,
    prepared_concurrency: Option<u64>,
    requested_concurrency: Option<usize>,
    memory_limit: Option<String>,
    pool_vram: Option<String>,
    pool_ram: Option<String>,
    kv_cache_limit: String,
    kv_cache_extend: String,
    scheduler_policy: String,
    bind: std::net::SocketAddr,
    sleep_on_idle_seconds: Option<u64>,
    sleep_on_idle_level: String,
    wake_on_request: bool,
    estimates: Option<Estimates>,
}

#[derive(Serialize)]
struct Rank {
    gpu: i32,
    architecture: [i32; 2],
    integrated: bool,
    memory_class: DeviceMemoryClass,
    free_bytes: u64,
    total_bytes: u64,
    fixed_device_bytes: u64,
    fixed_mapped_host_bytes: Option<u64>,
    occupied_limit_bytes: Option<u64>,
    estimated_cache_and_pool_bytes: Option<u64>,
}

#[derive(Serialize)]
struct Estimates {
    concurrency: u64,
    concurrency_reason: Option<String>,
    memory: MemoryEstimate,
    cache: CacheEstimate,
    speculation: Option<SpeculationPlan>,
    physical_page_tokens: u64,
    logical_page_tokens: u64,
    kv_ceiling_tokens: Option<u64>,
    kv_extent_tokens: Option<u64>,
    preferred_kv_tokens: Option<u64>,
    draft_pages_per_request: u64,
    host_kv_floor_tokens: Option<u64>,
    effective_kv_extension: &'static str,
    embedding_resident_scales: Option<bool>,
    embedding_prefetch: Option<bool>,
    embedding_defer_row_cache: Option<bool>,
    effective_kv_limit: Option<String>,
    minimum_kv_tokens: u64,
    host_kv_tokens: u64,
    device_kv_tokens: u64,
    embedding_storage: Option<&'static str>,
    embedding_cache_bytes: Option<u64>,
}

enum PlanCoreTarget {
    Local(std::path::PathBuf, Option<Entry>),
    Remote {
        source: String,
        hub_options: flare::options::HubOptions,
    },
}

pub fn run(
    mut args: Run,
    config: &Configuration,
    json: bool,
    matches: &clap::ArgMatches,
) -> Result<()> {
    if !args.gpus.is_empty() {
        environment::configure(&args.gpus)?;
    }
    let mut progress = StartupProgress::silent();
    let plan = match try_local_core(&args, &mut progress)? {
        PlanCoreTarget::Local(root, lease) => {
            crate::apply_catalog_config(&root, &mut args, config, &mut progress)?;
            let (selection, _, topology) = trust::build_capability_selection(&args);
            resolve(
                args,
                config,
                matches,
                &root,
                lease.as_ref(),
                selection,
                topology.as_ref(),
            )?
        }
        PlanCoreTarget::Remote {
            source,
            hub_options,
        } => {
            if args.verify_weights {
                return Err(
                    "--verify-weights requires a local or cached core; remote planning reads signed metadata only"
                        .into(),
                );
            }
            if args.hub.tensor_parallel.len() > 1 {
                return Err("select one tensor-parallel size for a run".into());
            }
            let fetched = crate::hub::remote_metadata(&source, &hub_options, args.gpus.len())?;
            let resolved = resolve_remote_identity(&fetched, &args)?;
            let catalog = VerifiedCore::authenticate_metadata_catalog(
                &fetched.manifest,
                fetched.body_store(),
                &resolved.profiles,
            )?;
            if let Ok(names) = VerifiedCore::catalog_model_names_for(&catalog) {
                let refs: Vec<&str> = names.iter().map(String::as_str).collect();
                let had_gpus = !args.gpus.is_empty();
                config
                    .apply_model(
                        &mut args.serving,
                        Some(&mut args.server.served_model_name),
                        &refs,
                    )
                    .map_err(|error| error.to_string())?;
                if !had_gpus && !args.gpus.is_empty() {
                    progress.with_animation_paused(|| environment::configure(&args.gpus))?;
                }
            }
            let (selection, _, topology) = trust::build_capability_selection(&args);
            resolve_remote(
                args,
                config,
                matches,
                &fetched,
                &catalog,
                selection,
                topology.as_ref(),
            )?
        }
    };
    if json {
        println!("{}", serde_json::to_string_pretty(&plan)?);
    } else {
        print!("{plan}");
    }
    Ok(())
}

fn try_local_core(args: &Run, progress: &mut StartupProgress) -> Result<PlanCoreTarget> {
    let core = args.core.as_ref().ok_or("rank zero requires a core")?;
    if crate::hub::is_repository(core) && !args.hub.offline {
        let text = core.to_str().ok_or("repository must be UTF-8")?;
        // Avoid creating an empty cache root when inspecting an uncached remote core.
        let cache_root = crate::cache_support::model_root(args.hub.core_cache.as_deref())
            .map_err(|error| error.to_string())?;
        if cache_root.exists() {
            let store = flare_helios::core::cache::Root::open(&cache_root)?;
            if let Some((entry, pinned)) = crate::cache_support::local_model(&store, core)
                .map_err(|error| error.to_string())?
            {
                let (entry, _) = crate::hub::refresh_model(
                    &store,
                    entry,
                    pinned,
                    args,
                    crate::CoreSource::Installed,
                )?;
                let root = entry.directory().canonicalize().map_err(|e| {
                    format!("cannot access core {}: {e}", entry.directory().display())
                })?;
                return Ok(PlanCoreTarget::Local(root, Some(entry)));
            }
        }
        // Resolve hardware options once and reuse them if the cache lookup misses.
        let hub_options = crate::hub::resolve_hardware(text, &args.hub, args.gpus.len())?;
        return match crate::hub::cached_for_plan(text, &hub_options, args) {
            Ok(entry) => {
                let root = entry.directory().canonicalize().map_err(|e| {
                    format!("cannot access core {}: {e}", entry.directory().display())
                })?;
                Ok(PlanCoreTarget::Local(root, Some(entry)))
            }
            Err(error) if error.is::<flare::hub::MissingCachedSource>() => {
                Ok(PlanCoreTarget::Remote {
                    source: text.to_owned(),
                    hub_options,
                })
            }
            Err(error) => Err(error),
        };
    }
    let (root, _, lease) =
        crate::resolve_core_path(args, crate::CoreSource::Installed, progress)?;
    Ok(PlanCoreTarget::Local(root, lease))
}

fn resolve_remote_identity(
    fetched: &flare::hub::RemoteCoreMetadata,
    args: &Run,
) -> Result<flare::trust::ResolvedIdentity> {
    let payload_claim = flare_helios::core::protection::Claim::read(&fetched.manifest)?;
    let claim = CoreClaim {
        signer: payload_claim.signer,
        namespace: payload_claim.namespace,
        official_source: payload_claim.official_source,
        development: payload_claim.development,
    };
    flare::trust::resolve_identity_for_claim(
        claim,
        &args.publisher_keys,
        &[],
        &(&args.hub).into(),
        args.trust_store.as_deref(),
    )
}

fn resolve_remote(
    args: Run,
    config: &Configuration,
    matches: &clap::ArgMatches,
    fetched: &flare::hub::RemoteCoreMetadata,
    catalog: &flare_helios::core::protection::VerifiedCore,
    selection: CapabilitySelection,
    topology: Option<&GpuTopology>,
) -> Result<Plan> {
    let pinned = args.deployment.is_some();
    let tensor_parallel = trust::requested_tensor_parallel(&args, args.deployment.as_deref());
    let (core, selected_deployment) = VerifiedCore::open_metadata_only(
        catalog,
        &fetched.locations,
        Some(&fetched.primary_tensors),
        flare_helios::runtime_core::MetadataSelection {
            deployment_id: args.deployment.as_deref(),
            tensor_parallel,
            capability_selection: (!pinned).then_some(&selection),
            rank: args.rank.filter(|&rank| rank != 0 || args.prestaged),
        },
    )?;
    let identity = core.identity()?;
    if identity.cluster.is_some() {
        return Err(MULTI_HOST.into());
    }
    let companions = core.required_companions()?;
    let (download_bytes, download_files) = fetched.download_closure(&companions)?;
    let source = Source::remote(
        fetched,
        &core.publisher().name,
        download_bytes,
        download_files,
    );
    let profile = core.serving_profile()?;
    build_plan(
        args,
        config,
        matches,
        source,
        identity.tensor_parallel,
        core.deployment_id().map(str::to_owned),
        selected_deployment.as_ref(),
        profile,
        selection,
        topology,
    )
}

fn resolve(
    args: Run,
    config: &Configuration,
    matches: &clap::ArgMatches,
    root: &Path,
    lease: Option<&Entry>,
    selection: CapabilitySelection,
    topology: Option<&GpuTopology>,
) -> Result<Plan> {
    let pinned = args.deployment.is_some();
    let review = trust::review_selection(
        root,
        &args,
        args.deployment.as_deref(),
        (!pinned).then(|| selection.clone()),
    )?;
    let core = review.core();
    let identity = core.identity()?;
    if identity.cluster.is_some() {
        return Err(MULTI_HOST.into());
    }
    if args.verify_weights {
        core.verify_stored_data()?;
    }
    let source = Source::read(&args, lease, &review.disclosure.publisher);
    let profile = core.serving_profile()?;
    build_plan(
        args,
        config,
        matches,
        source,
        identity.tensor_parallel,
        core.deployment_id().map(str::to_owned),
        review.selected_deployment.as_ref(),
        profile,
        selection,
        topology,
    )
}

#[allow(clippy::too_many_arguments)]
fn build_plan(
    mut args: Run,
    config: &Configuration,
    matches: &clap::ArgMatches,
    core_source: Source,
    tensor_parallel: u32,
    deployment: Option<String>,
    selected_deployment: Option<&SelectedDeployment>,
    profile: ServingProfile<'_>,
    selection: CapabilitySelection,
    topology: Option<&GpuTopology>,
) -> Result<Plan> {
    let explicit = !args.gpus.is_empty();
    let pinned = args.deployment.is_some();
    let contract = profile.contract;
    let names: Vec<_> = std::iter::once(contract.model_id.as_str())
        .chain(contract.served_names.iter().map(String::as_str))
        .collect();
    config
        .apply_model(
            &mut args.serving,
            Some(&mut args.server.served_model_name),
            &names,
        )
        .map_err(|e| e.to_string())?;
    profile.validate_parameters(&args.core_parameter_defaults())?;
    let cap = profile.deployment.as_ref();
    if selection.devices.is_empty() {
        return Err("no visible GPU capabilities for planning. Use `flare inspect CORE` for prepared limits".into());
    }
    let mut setting_sources = settings::sources(&args, config, matches);
    let mut used_nvlink_clique = None;
    let placement = if !explicit {
        // Pinned deployments skip topology selection in the launcher.
        let placement = crate::select_core_gpus(
            &args,
            &profile.ranks,
            false,
            cap,
            profile.shared_ceiling.for_devices(&selection.devices),
            if pinned { None } else { topology },
        )?;
        used_nvlink_clique = placement.used_nvlink_clique;
        args.serving.gpus = placement.gpus;
        if pinned || topology.is_none_or(|t| t.gpus.is_empty()) {
            "rank order"
        } else {
            "automatic"
        }
    } else {
        "explicit GPU order"
    };
    // With an explicit mask the probe returns devices in rank order. Automatic placement
    // instead indexes the full visible list and may skip incompatible display GPUs.
    let devices = args
        .gpus
        .iter()
        .enumerate()
        .map(|(rank, &gpu)| {
            selection
                .devices
                .get(if explicit { rank } else { gpu as usize })
                .copied()
                .ok_or_else(|| format!("GPU {gpu} is absent from the capability probe"))
        })
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let zero_kv = cap.map_or_else(
        || {
            contract.page_tokens == 0
                && contract
                    .model_contract
                    .as_ref()
                    .is_some_and(flare_helios::core::schema::is_zero_kv_contract)
        },
        flare_helios::runtime_core::DeploymentCapabilities::is_zero_kv,
    );
    let mut options = args.load_options();
    if zero_kv {
        let ignored = options.strip_zero_kv_cache_options();
        if !ignored.is_empty() {
            eprintln!(
                "Ignoring {} for this plan: model core has no KV cache.",
                ignored.join(", ")
            );
        }
        for key in ["kv_cache_limit", "kv_cache_extend"] {
            setting_sources.insert(key, "auto");
        }
        for key in [
            "lossless_kv_compression",
            "prefix_cache_memory",
            "prefix_cache_disk",
            "prefix_cache_disk_limit",
            "prefix_cache_pool",
            "prefix_cache_drain_on_shutdown",
            "prefix_cache_max_age",
            "prefix_cache_background_batch_bytes",
        ] {
            setting_sources.insert(key, "default");
        }
    }
    let estimate = profile.estimate(&devices, selection.host_ram.unwrap_or_default(), &options)?;
    let unified_budget = policy::ServingMemoryBudget::for_unified_host(
        options.memory_limit,
        profile.shared_ceiling.for_devices(&devices),
        devices.iter().map(|d| (d.memory_class, d.memory)),
    );
    let ranks = devices
        .iter()
        .enumerate()
        .map(|(i, d)| Rank {
            gpu: args.gpus[i],
            architecture: d.architecture,
            integrated: d.is_unified(),
            memory_class: d.memory_class,
            free_bytes: d.memory.free,
            total_bytes: d.memory.total,
            fixed_device_bytes: cap.map_or(profile.ranks[i].device_bytes, |c| {
                c.ranks[i].fixed_device_bytes
            }),
            fixed_mapped_host_bytes: cap.map(|c| c.ranks[i].fixed_mapped_host_bytes),
            occupied_limit_bytes: if d.is_unified() {
                unified_budget.and_then(|(_, _, budget)| budget.occupied)
            } else {
                policy::ServingMemoryBudget::for_device(
                    options.memory_limit,
                    d.memory_class,
                    d.memory.total,
                )
                .occupied
            },
            estimated_cache_and_pool_bytes: estimate.as_ref().map(|e| e.cache_and_pool_bytes[i]),
        })
        .collect();
    let estimates = estimate.zip(cap).map(|(e, c)| Estimates {
        concurrency: e.concurrency,
        concurrency_reason: e.concurrency_reason,
        memory: e.memory,
        cache: e.cache,
        speculation: e.speculation,
        physical_page_tokens: c.page_tokens,
        logical_page_tokens: c.logical_page_tokens,
        kv_ceiling_tokens: e
            .kv_ceiling_pages
            .map(|p| p.saturating_mul(c.logical_page_tokens)),
        kv_extent_tokens: e
            .kv_extent_pages
            .map(|p| p.saturating_mul(c.logical_page_tokens)),
        preferred_kv_tokens: e.preferred_kv_tokens,
        draft_pages_per_request: e.draft_pages_per_request,
        host_kv_floor_tokens: e
            .host_kv_floor_pages
            .map(|p| p.saturating_mul(c.logical_page_tokens)),
        effective_kv_extension: match e.host_kv_pages {
            _ if c.is_zero_kv() => "no KV cache",
            _ if devices.iter().any(flare_helios::runtime_core::DeviceCapability::is_unified) => {
                "off (unified memory)"
            }
            0 => "off",
            _ => "host RAM if VMM is supported",
        },
        embedding_resident_scales: e.embedding.map(|p| p.resident_scales),
        embedding_prefetch: e.embedding.map(|p| p.prefetch_enabled),
        embedding_defer_row_cache: e.embedding.map(|p| p.defer_row_cache),
        effective_kv_limit: e.kv_limit,
        host_kv_tokens: e.host_kv_pages.saturating_mul(c.logical_page_tokens),
        minimum_kv_tokens: e.minimum_kv_pages.saturating_mul(c.logical_page_tokens),
        device_kv_tokens: e.device_kv_pages.saturating_mul(c.logical_page_tokens),
        embedding_storage: e.embedding.map(|p| match p.storage {
            Storage::Ram => "ram",
            Storage::Disk => "disk",
        }),
        embedding_cache_bytes: e.embedding.map(|p| p.cache_bytes),
    });
    let source = |configured, set| match (configured, set) {
        (_, false) => SettingSource::Default,
        (true, _) => SettingSource::Config,
        _ => SettingSource::Cli,
    };
    let idle = args.server.sleep_on_idle.filter(|d| !d.is_zero());
    let wake = (args.server.wake_on_request || args.server.no_wake_on_request)
        .then_some(args.server.wake_on_request);
    let sleep = policy::resolve_sleep_wake(
        idle,
        source(args.server.sleep_on_idle_from_config, idle.is_some()),
        wake,
        source(args.server.wake_on_request_from_config, wake.is_some()),
        zero_kv,
    )?;
    let default_level = flare_helios::execution::SleepLevel::for_memory_topology(
        devices
            .iter()
            .any(flare_helios::runtime_core::DeviceCapability::is_unified),
    );
    let sleep_level = args.server.sleep_on_idle_level.unwrap_or_default();
    Ok(Plan {
        source: core_source,
        setting_sources,
        deployment_candidates: profile.candidates.to_vec(),
        placement,
        used_nvlink_clique,
        visible_gpu_count: selection.devices.len(),
        prefix_cache: PrefixCache::from(&options),
        effective_sleep_level: idle.map(|_| sleep_level.resolve(default_level).as_u8()),
        prefill_chunk_tokens: contract.prefill_chunk_size,
        embedding_table_storage: args.embedding_table_storage.map_or("auto", |v| v.as_str()),
        requested_mtp_draft_tokens: options.mtp_draft_tokens,
        model: contract.model_id.clone(),
        deployment,
        mode: cap.map(|c| c.mode_label()),
        selection_summary: selected_deployment.map(|s| s.summary.clone()),
        tensor_parallel,
        ranks,
        host_ram_bytes: selection.host_ram,
        max_sequence_tokens: contract.max_sequence_tokens,
        prepared_concurrency: cap.map(|c| c.max_active).or(contract.max_active),
        requested_concurrency: options.max_concurrency,
        memory_limit: options.memory_limit.map(|m| m.to_string()),
        pool_vram: options.pool_vram_limit.map(|m| m.to_string()),
        pool_ram: options.pool_ram_limit.map(|m| m.to_string()),
        kv_cache_limit: options.kv_cache_limit.to_string(),
        kv_cache_extend: options.kv_cache_extend.to_string(),
        bind: args.bind_address(),
        served_model_name: args.server.served_model_name,
        scheduler_policy: args.server.scheduler_policy,
        sleep_on_idle_seconds: sleep.sleep_on_idle.map(|d| d.as_secs()),
        sleep_on_idle_level: sleep_level.to_string(),
        wake_on_request: sleep.wake_on_request,
        estimates,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cli::{Cli, Command};
    use clap::{CommandFactory, FromArgMatches};
    use flare_helios::runtime_core::{DeviceCapability, MemorySnapshot, policy::VisibleGpu, wire};
    use std::path::PathBuf;

    fn configure_caches(
        deployment: &mut flare_helios::core::export::PublishDeployment,
        active: u64,
    ) {
        let contract = deployment.body.contract.as_mut().unwrap();
        contract.max_active = Some(active);
        contract.max_sequence_tokens = 32768;
        contract.page_tokens = 64;
        for (name, capacity, maximum, address) in [
            ("state", wire::Capacity::StateRows, 5, 0x100000000),
            ("kv", wire::Capacity::KvPages, 8192, 0x200000000),
        ] {
            deployment.ranks[0].body.allocations.push(
                flare_helios::core::schema::wire::Allocation {
                    name: name.into(),
                    alignment: 65536,
                    address: Some(address),
                    sizing: Some(wire::Sizing {
                        capacity: capacity as i32,
                        unit_bytes: 65536,
                        maximum,
                        ..Default::default()
                    }),
                    ..Default::default()
                },
            );
        }
    }

    fn signed_core(dir: &Path) -> (PathBuf, PathBuf) {
        let (root, profile, _, _) =
            crate::hub::tests::publish_fixture(dir, "test-tp1", "sm120", "org/test", |req| {
                configure_caches(&mut req.deployments[0], 8);
            });
        (root, profile)
    }

    fn arguments(
        dir: &Path,
        core: &Path,
        profile: &Path,
        config: &Configuration,
        flags: &[&str],
    ) -> (Run, clap::ArgMatches) {
        let store = dir.join("trust.toml");
        let cache = dir.join("cache");
        let mut matches = Cli::command()
            .try_get_matches_from(
                [
                    "flare",
                    "plan",
                    core.to_str().unwrap(),
                    "--json",
                    "--offline",
                    "--publisher-keys",
                    profile.to_str().unwrap(),
                    "--trust-store",
                    store.to_str().unwrap(),
                    "--core-cache",
                    cache.to_str().unwrap(),
                ]
                .into_iter()
                .chain(flags.iter().copied()),
            )
            .unwrap();
        let mut cli = Cli::from_arg_matches(&matches).unwrap();
        config.apply(&mut cli, &matches, dir).unwrap();
        let Command::Plan(plan) = cli.command else {
            panic!("expected a plan")
        };
        assert!(plan.json);
        (plan.into_run(), matches.remove_subcommand().unwrap().1)
    }

    fn device(architecture: [i32; 2], integrated: bool) -> DeviceCapability {
        DeviceCapability {
            architecture,
            memory_class: if integrated {
                DeviceMemoryClass::UnifiedDedicated
            } else {
                DeviceMemoryClass::Discrete
            },
            memory: MemorySnapshot {
                free: 12 << 30,
                total: 16 << 30,
            },
            installed_ram_bytes: None,
            multi_processor_count: None,
        }
    }

    fn plan(
        (mut args, matches): (Run, clap::ArgMatches),
        config: &Configuration,
        devices: Vec<DeviceCapability>,
    ) -> Result<Plan> {
        let mut progress = StartupProgress::silent();
        let (root, _, lease) =
            crate::resolve_core_path(&args, crate::CoreSource::Installed, &mut progress)?;
        crate::apply_catalog_config(&root, &mut args, config, &mut progress)?;
        let topology = GpuTopology {
            gpus: devices
                .iter()
                .enumerate()
                .map(|(i, d)| VisibleGpu {
                    ordinal: i as i32,
                    architecture: d.architecture,
                    memory_class: d.memory_class,
                    platform: None,
                    free_bytes: d.memory.free,
                    total_bytes: d.memory.total,
                })
                .collect(),
            nvlink_pairs: vec![],
        };
        let selection = CapabilitySelection {
            devices,
            host_ram: Some(MemorySnapshot {
                free: 16 << 30,
                total: 32 << 30,
            }),
            options: args.load_options(),
        };
        resolve(
            args,
            config,
            &matches,
            &root,
            lease.as_ref(),
            selection,
            Some(&topology),
        )
    }

    #[test]
    fn preview_uses_signed_geometry_and_config_without_writing_trust_or_exposing_credentials() {
        let temp = tempfile::tempdir().unwrap();
        let dir = temp.path();
        let (core, profile) = signed_core(dir);
        let config = Configuration::parse(
            r#"
            [server]
            port = 9000
            api_key = "private-value"
            sleep_on_idle = "5m"
            scheduler_policy = "throughput"
            [memory]
            limit = "10G"
            kv_cache_limit = "memory"
            [models.orbit-offline]
            max_concurrency = 3
        "#,
        )
        .unwrap();
        let args = arguments(
            dir,
            &core,
            &profile,
            &config,
            &["--kv-cache-limit", "context", "--port", "8010"],
        );
        let report = plan(
            args,
            &config,
            vec![device([8, 6], false), device([12, 0], false)],
        )
        .unwrap();
        assert!(report.to_string().contains("GPU 1 · SM120"));
        let value = serde_json::to_value(&report).unwrap();
        assert_eq!(value["deployment"], "test-tp1");
        assert_eq!(value["placement"], "automatic");
        assert_eq!(value["visible_gpu_count"], 2);
        assert_eq!(value["used_nvlink_clique"], serde_json::Value::Null);
        assert_eq!(value["setting_sources"]["memory_limit"], "config");
        assert_eq!(value["setting_sources"]["max_concurrency"], "config");
        assert_eq!(value["setting_sources"]["port"], "cli");
        assert_eq!(value["setting_sources"]["kv_cache_limit"], "cli");
        assert_eq!(value["effective_sleep_level"], 1);
        assert_eq!(value["prefix_cache"]["enabled"], false);
        assert_eq!(value["estimates"]["cache"]["execution_rows"], 4);
        assert_eq!(
            value["estimates"]["cache"]["ranks"][0]["kv_bytes"],
            32 << 20
        );
        assert_eq!(value["estimates"]["memory"]["host_kv_bytes"], 0);
        assert_eq!(value["ranks"][0]["gpu"], 1);
        assert_eq!(value["ranks"][0]["occupied_limit_bytes"], 10u64 << 30);
        assert_eq!(value["estimates"]["memory"]["device_headroom_bytes"], 0);
        assert_eq!(value["requested_concurrency"], 3);
        assert_eq!(value["estimates"]["concurrency"], 3);
        assert_eq!(value["estimates"]["device_kv_tokens"], 32768);
        assert_eq!(value["memory_limit"], "10GiB");
        assert_eq!(value["bind"], "127.0.0.1:8010");
        assert_eq!(value["scheduler_policy"], "throughput");
        assert_eq!(value["sleep_on_idle_seconds"], 300);
        assert_eq!(value["wake_on_request"], true);
        assert!(!value.to_string().contains("private-value"));
        assert!(!dir.join("trust.toml").exists());
        assert!(!dir.join("cache").exists());
    }

    #[test]
    fn preview_rejects_a_signed_text_core_without_cache_allocations() {
        let temp = tempfile::tempdir().unwrap();
        let dir = temp.path();
        let (core, profile, _, _) = crate::hub::tests::signed_payload_fixture(dir);
        let config = Configuration::default();
        let args = arguments(dir, &core, &profile, &config, &[]);
        let error = plan(args, &config, vec![device([12, 0], false)])
            .err()
            .unwrap();
        assert!(
            error
                .to_string()
                .contains("continuation-row and KV-page allocations"),
            "{error}"
        );
        assert!(!dir.join("trust.toml").exists());
    }

    #[test]
    fn requested_concurrency_filters_the_signed_deployment_catalog() {
        use flare_helios::core::export::{PublishDeployment, PublishRank};
        let temp = tempfile::tempdir().unwrap();
        let dir = temp.path();
        let (core, profile, _, _) =
            crate::hub::tests::publish_fixture(dir, "single", "sm120", "org/test", |request| {
                configure_caches(&mut request.deployments[0], 1);
                let single = &request.deployments[0];
                let mut body = single.body.clone();
                body.deployment_id = "batch".into();
                body.contract.as_mut().unwrap().max_active = Some(4);
                let rank = &single.ranks[0];
                let mut rank_body = rank.body.clone();
                rank_body.deployment_id = body.deployment_id.clone();
                let mut payloads = rank.payloads.clone();
                payloads[0].relative = "weights/batch.safetensors".into();
                request.deployments.push(PublishDeployment {
                    body,
                    ranks: vec![PublishRank {
                        body: rank_body,
                        payloads,
                        resources: rank.resources.clone(),
                    }],
                    payloads: vec![],
                });
            });
        let config = Configuration::default();
        let args = arguments(dir, &core, &profile, &config, &["--max-concurrency", "2"]);
        let selected = plan(args, &config, vec![device([12, 0], false)]).unwrap();
        assert_eq!(selected.deployment.as_deref(), Some("batch"));
        assert!(selected.to_string().contains("filtered single"));
        assert_eq!(selected.deployment_candidates.len(), 2);
        assert!(
            selected
                .deployment_candidates
                .iter()
                .any(|c| c.deployment == "single"
                    && c.outcome == "filtered"
                    && c.reason.contains("max_active"))
        );
        assert!(
            selected
                .deployment_candidates
                .iter()
                .any(|c| c.deployment == "batch" && c.outcome == "selected")
        );
        let args = arguments(dir, &core, &profile, &config, &["--deployment", "single"]);
        let pinned = plan(args, &config, vec![device([12, 0], false)]).unwrap();
        assert_eq!(pinned.deployment.as_deref(), Some("single"));
        assert_eq!(pinned.estimates.unwrap().concurrency, 1);
    }

    #[test]
    fn cached_version_stays_pinned_without_changing_the_default() {
        let temp = tempfile::tempdir().unwrap();
        let dir = temp.path();
        let (core, profile, publisher, commit) = crate::hub::tests::signed_payload_fixture(dir);
        let cache = dir.join("cache");
        let (store, first) = crate::tests::install_fixture(&core, &publisher, &cache, "first");
        let (_, second) = crate::tests::install_fixture(&core, &publisher, &cache, "second");
        let model = flare_helios::core::cache::model_key("owner/offline").unwrap();
        let entry = store.entry(&model, &first).unwrap();
        let metadata = flare_helios::core::reader::Metadata::open(&core).unwrap();
        let selector = serde_json::json!(["huggingface", "owner/offline", commit, null, []]);
        store
            .publish_source_ref(
                &selector.to_string(),
                &commit,
                &entry,
                *flare_helios::core::PayloadId::of(&metadata.envelope).as_bytes(),
            )
            .unwrap();
        let config = Configuration::default();
        let pinned = format!("owner/offline@{first}");
        let (mut args, _) = arguments(dir, Path::new(&pinned), &profile, &config, &[]);
        args.serving.hub.offline = false;
        args.serving.hub.token_file = Some(dir.join("missing-token"));
        let mut progress = StartupProgress::silent();
        let (root, _, lease) =
            crate::resolve_core_path(&args, crate::CoreSource::Installed, &mut progress).unwrap();
        assert_eq!(lease.unwrap().id(), first);
        assert_eq!(root, entry.directory().canonicalize().unwrap());
        let origin = serde_json::json!([
            "huggingface",
            "owner/offline",
            "gb10",
            "model.safetensors",
            [1]
        ]);
        store
            .publish_entry_source(
                &origin.to_string(),
                &commit,
                &entry,
                *flare_helios::core::PayloadId::of(&metadata.envelope).as_bytes(),
            )
            .unwrap();
        let source = Source::read(&args, Some(&entry), "owner");
        assert_eq!(source.version.as_deref(), Some(first.as_str()));
        assert_eq!(source.revision.as_deref(), Some("gb10"));
        assert_eq!(source.commit.as_deref(), Some(commit.as_str()));
        assert_eq!(source.cached_tp_sizes, vec![1]);
        let cached = crate::hub::cached(&format!("owner/offline@{commit}"), &args).unwrap();
        assert_eq!(cached.id(), first);
        assert_eq!(store.resolve(&model).unwrap().unwrap().id(), second);
        assert!(!dir.join("trust.toml").exists());
    }

    #[test]
    fn prefix_cache_details_exclude_paths_and_preserve_explicit_defaults() {
        let temp = tempfile::tempdir().unwrap();
        let dir = temp.path();
        let (core, profile) = signed_core(dir);
        let config = Configuration::parse("[prefix_cache]\nbackground_batch_bytes='8M'").unwrap();
        let (args, matches) = arguments(
            dir,
            &core,
            &profile,
            &config,
            &[
                "--prefix-cache-disk",
                "/private/cache",
                "--prefix-cache-disk-limit",
                "1G",
                "--prefix-cache-drain-on-shutdown=0.5s",
                "--kv-cache-limit",
                "auto",
            ],
        );
        let sources = settings::sources(&args, &config, &matches);
        assert_eq!(sources["kv_cache_limit"], "cli");
        assert_eq!(sources["prefix_cache_background_batch_bytes"], "config");
        let prefix = PrefixCache::from(&args.load_options());
        assert!(prefix.enabled && prefix.disk);
        assert_eq!(prefix.disk_limit_bytes, Some(1 << 30));
        assert_eq!(prefix.drain_on_shutdown, "0.5s");
        assert_eq!(prefix.background_batch_bytes, 8 << 20);
        assert!(
            !serde_json::to_string(&prefix)
                .unwrap()
                .contains("/private/cache")
        );
    }

    #[test]
    fn planning_rejects_launch_and_trust_options_at_parse_time() {
        for flag in [
            "--hosts",
            "--roce-switch-only",
            "--roce-ring",
            "--roce-chain",
            "--roce-proxy",
            "--roce-hairpin",
            "--rank",
            "--rendezvous",
            "--agents-file",
            "--controller-key",
            "--transfer-streams",
            "--stage-only",
            "--prestaged",
            "--api-key-file",
            "--video-dir",
            "--audio-voices-dir",
            "--adapter-dir",
            "--no-advertise",
            "--bypass-performance-check",
            "--no-scheduler-cost-cache",
            "--dangerously-approve-key",
            "--dangerously-accept-publisher",
        ] {
            let err = Cli::command()
                .try_get_matches_from(["flare", "plan", "core", flag])
                .unwrap_err();
            assert_eq!(
                err.kind(),
                clap::error::ErrorKind::UnknownArgument,
                "{flag}: {err}"
            );
        }
    }

    #[test]
    fn auto_concurrency_steps_down_but_explicit_limits_fail_closed() {
        let temp = tempfile::tempdir().unwrap();
        let dir = temp.path();
        let (core, profile) = signed_core(dir);
        let config = Configuration::default();
        let preview = |flags: &[&str]| {
            plan(
                arguments(dir, &core, &profile, &config, flags),
                &config,
                vec![device([12, 0], true)],
            )
        };
        let report = preview(&["--gpus", "3", "--sleep-on-idle", "60s"]).unwrap();
        assert_eq!(report.ranks[0].gpu, 3);
        assert_eq!(report.memory_limit, None);
        assert_eq!(report.ranks[0].occupied_limit_bytes, None);
        let fractional = preview(&["--memory-limit", "0.5"]).unwrap();
        assert_eq!(fractional.ranks[0].occupied_limit_bytes, Some(8 << 30));
        let memory = fractional.estimates.unwrap().memory;
        assert_eq!(memory.device_headroom_bytes, 0);
        assert_eq!(memory.host_reserve_bytes, 0);
        assert_eq!(report.placement, "explicit GPU order");
        assert_eq!(report.effective_sleep_level, Some(2));
        let estimates = report.estimates.unwrap();
        assert_eq!(estimates.concurrency, 4);
        assert!(estimates.concurrency_reason.is_some());
        assert!(estimates.memory.host_reserve_bytes > 0);
        assert!(estimates.memory.device_headroom_bytes > 0);
        let reserved = preview(&["--memory-limit=-1G"]).unwrap();
        assert_eq!(reserved.ranks[0].occupied_limit_bytes, None);
        let memory = reserved.estimates.unwrap().memory;
        assert_eq!(memory.device_headroom_bytes, 1 << 30);
        assert_eq!(memory.host_reserve_bytes, 0);

        let shared_dev = DeviceCapability {
            memory_class: DeviceMemoryClass::UnifiedShared,
            installed_ram_bytes: Some(32 << 30),
            ..device([12, 0], true)
        };
        let shared_auto = plan(
            arguments(dir, &core, &profile, &config, &[]),
            &config,
            vec![shared_dev],
        )
        .unwrap();
        assert_eq!(shared_auto.ranks[0].occupied_limit_bytes, Some((12u64 << 30) * 4 / 5));
        assert_eq!(shared_auto.ranks[0].memory_class, DeviceMemoryClass::UnifiedShared);
        let shared_est = shared_auto.estimates.unwrap();
        assert!(shared_est.memory.device_headroom_bytes > 0);
        assert!(shared_est.memory.host_reserve_bytes > 0);
        assert_eq!(shared_est.concurrency, 4);
        assert_eq!(shared_est.effective_kv_limit.as_deref(), Some("shared"));
        assert_eq!(shared_est.device_kv_tokens, 4 * 32768);
        let pinned = plan(
            arguments(dir, &core, &profile, &config, &["--deployment", "test-tp1"]),
            &config,
            vec![shared_dev],
        )
        .unwrap();
        assert_eq!(pinned.ranks[0].occupied_limit_bytes, shared_auto.ranks[0].occupied_limit_bytes);
        let greedy = plan(
            arguments(dir, &core, &profile, &config, &["--memory-limit", "greedy"]),
            &config,
            vec![shared_dev],
        )
        .unwrap();
        assert_eq!(greedy.memory_limit.as_deref(), Some("greedy"));
        assert_eq!(greedy.ranks[0].occupied_limit_bytes, None);
        let greedy_est = greedy.estimates.unwrap();
        assert!(greedy_est.memory.device_headroom_bytes > 0);
        assert!(greedy_est.memory.host_reserve_bytes > 0);
        assert_eq!(greedy_est.effective_kv_limit.as_deref(), Some("memory"));
        assert_eq!(greedy_est.device_kv_tokens, 8192 * 64);
        assert_eq!(estimates.effective_kv_extension, "off (unified memory)");
        assert_eq!(estimates.effective_kv_limit.as_deref(), Some("memory"));
        assert_eq!(estimates.device_kv_tokens, 8192 * 64);
        let limited = preview(&["--kv-cache-limit", "128"])
            .unwrap()
            .estimates
            .unwrap();
        assert_eq!(limited.concurrency, 2);
        assert_eq!(limited.device_kv_tokens, 128);
        assert!(preview(&["--kv-cache-limit", "128", "--max-concurrency", "3"]).is_err());
        assert!(preview(&["--max-concurrency", "5"]).is_err());
        assert!(preview(&["--memory-limit", "1M"]).is_err());
        assert!(preview(&["--deployment", "missing"]).is_err());
        assert!(preview(&["--tensor-parallel", "2"]).is_err());
        assert!(preview(&["--core-parameter", "missing=1"]).is_err());
        let unverified = arguments(dir, &core, &profile, &config, &[]);
        std::fs::write(&profile, "[]").unwrap();
        assert!(plan(unverified, &config, vec![device([12, 0], false)]).is_err());
        assert!(!dir.join("trust.toml").exists());
    }

    #[test]
    fn shared_workstation_plan_and_authorized_core_keep_the_first_resident_budget() {
        use flare_helios::core::{export::{PublishDeployment, PublishRank}, schema::wire::Allocation};
        let temp = tempfile::tempdir().unwrap();
        let dir = temp.path();
        let (core, profile, publisher, _) =
            crate::hub::tests::publish_fixture(dir, "fixed", "sm121", "org/test", |request| {
                let fixed = &mut request.deployments[0];
                fixed.body.architecture = vec![12, 1];
                configure_caches(fixed, 4);
                fixed.body.contract.as_mut().unwrap().max_sequence_tokens = 262_144;
                let mut body = fixed.body.clone();
                body.deployment_id = "pooled".into();
                let rank = &mut fixed.ranks[0];
                let mut rank_body = rank.body.clone();
                rank_body.deployment_id = body.deployment_id.clone();
                rank_body.allocations.push(Allocation {
                    name: "pool".into(),
                    alignment: 65536,
                    address: Some(0x400000000),
                    sizing: Some(wire::Sizing {
                        capacity: wire::Capacity::DevicePool as i32,
                        unit_bytes: 65536,
                        minimum: 1,
                        maximum: 16384,
                        ..Default::default()
                    }),
                    ..Default::default()
                });
                rank.body.allocations.push(Allocation {
                    name: "fixed-storage".into(),
                    nbytes: 8 << 30,
                    alignment: 65536,
                    address: Some(0x400000000),
                    ..Default::default()
                });
                let mut payloads = rank.payloads.clone();
                payloads[0].relative = "weights/pooled.safetensors".into();
                let resources = rank.resources.clone();
                request.deployments.push(PublishDeployment {
                    body,
                    ranks: vec![PublishRank {
                        body: rank_body,
                        payloads,
                        resources,
                    }],
                    payloads: vec![],
                });
            });
        let config = Configuration::default();
        let shared = DeviceCapability {
            memory_class: DeviceMemoryClass::UnifiedShared,
            installed_ram_bytes: Some(16 << 30),
            ..device([12, 1], true)
        };
        let preview = |flags: &[&str]| {
            plan(arguments(dir, &core, &profile, &config, flags), &config, vec![shared])
        };
        // Half of installed RAM and 70% of 12 GiB free both miss 8 GiB plus context overhead.
        let report = preview(&[]).unwrap();
        assert_eq!(report.deployment.as_deref(), Some("fixed"));
        assert_eq!(report.ranks[0].occupied_limit_bytes, Some(9 << 30));
        assert_eq!(report.memory_limit, None);
        assert!(report.to_string().contains("75% of free unified memory"));
        let estimates = report.estimates.unwrap();
        assert!(estimates.device_kv_tokens >= 131_072);
        assert_eq!(estimates.effective_kv_limit.as_deref(), Some("shared"));
        assert!(estimates.memory.host_reserve_bytes > 0);
        assert!(estimates.memory.device_headroom_bytes > 0);
        let capped = preview(&["--memory-limit", "0.5"]).unwrap();
        assert_eq!(capped.deployment.as_deref(), Some("pooled"));
        assert_eq!(capped.ranks[0].occupied_limit_bytes, Some(8 << 30));

        // The same 32 GiB workstation can expose different CUDA capacities across carveouts.
        let gib = 1u64 << 30;
        for (total, free, expected) in [
            (214 * gib / 10, 2058 * gib / 100, 16 * gib),
            (214 * gib / 10, 20 * gib, 16 * gib),
            (16 * gib, 16 * gib, 16 * gib * 4 / 5),
        ] {
            let laptop = DeviceCapability {
                installed_ram_bytes: Some(32 * gib),
                memory: MemorySnapshot { free, total },
                ..shared
            };
            let plan = plan(arguments(dir, &core, &profile, &config, &[]), &config, vec![laptop]).unwrap();
            assert_eq!(plan.ranks[0].occupied_limit_bytes, Some(expected));
            assert_eq!(plan.deployment.as_deref(), Some("fixed"));
        }

        let selection = CapabilitySelection {
            devices: vec![shared],
            host_ram: Some(shared.memory),
            ..Default::default()
        };
        let (verified, _) = VerifiedCore::open_for_capabilities(
            &core, &[publisher], &selection, None, None,
        ).unwrap();
        let authorized = verified.authorize("local-development", false).unwrap();
        let (_, _, budget) = policy::ServingMemoryBudget::for_unified_host(
            None, authorized.shared_ceiling(), [(shared.memory_class, shared.memory)],
        ).unwrap();
        assert_eq!(budget.occupied, Some(9 << 30));
    }

    #[test]
    fn multi_rank_unified_preview_reports_shared_host_occupied_ceiling_across_ranks() {
        use flare_helios::core::export::PublishRank;
        let temp = tempfile::tempdir().unwrap();
        let dir = temp.path();
        let (core, profile, _, _) =
            crate::hub::tests::publish_fixture(dir, "test-tp2", "sm121", "org/test", |req| {
                let dep = &mut req.deployments[0];
                dep.body.tensor_parallel = 2;
                dep.body.architecture = vec![12, 1];
                configure_caches(dep, 8);
                let mut rank1_body = dep.ranks[0].body.clone();
                rank1_body.rank = 1;
                let mut rank1_payloads = dep.ranks[0].payloads.clone();
                rank1_payloads[0].relative = "weights/rank1.safetensors".into();
                let resources = dep.ranks[0].resources.clone();
                dep.ranks.push(PublishRank {
                    body: rank1_body,
                    payloads: rank1_payloads,
                    resources,
                });
            });
        let config = Configuration::default();
        let shared_rank = |total_gib: u64, free_gib: u64| DeviceCapability {
            architecture: [12, 1],
            memory_class: DeviceMemoryClass::UnifiedShared,
            memory: MemorySnapshot {
                free: free_gib << 30,
                total: total_gib << 30,
            },
            installed_ram_bytes: None,
            multi_processor_count: None,
        };
        let report = plan(
            arguments(dir, &core, &profile, &config, &[]),
            &config,
            vec![shared_rank(16, 12), shared_rank(14, 12)],
        )
        .unwrap();
        assert_eq!(report.ranks.len(), 2);
        assert_eq!(report.ranks[0].occupied_limit_bytes, Some(6 << 30));
        assert_eq!(report.ranks[1].occupied_limit_bytes, Some(6 << 30));
        assert!(report.to_string().contains("Rank 0"));
        assert!(report.to_string().contains("6.0 GiB cap"));
    }

    struct MockHubServer {
        endpoint: String,
        bytes_sent: std::sync::Arc<std::sync::atomic::AtomicU64>,
        range_hits: std::sync::Arc<std::sync::atomic::AtomicUsize>,
        redirect_hits: std::sync::Arc<std::sync::atomic::AtomicUsize>,
        stop: std::sync::Arc<std::sync::atomic::AtomicBool>,
        handle: Option<std::thread::JoinHandle<()>>,
    }

    impl Drop for MockHubServer {
        fn drop(&mut self) {
            self.stop
                .store(true, std::sync::atomic::Ordering::Relaxed);
            if let Some(addr) = self.endpoint.strip_prefix("http://") {
                let _ = std::net::TcpStream::connect(addr);
            }
            if let Some(handle) = self.handle.take() {
                let _ = handle.join();
            }
        }
    }

    #[derive(Clone, Copy)]
    enum MockMode {
        NormalRange,
        IgnoreRangeReturn200,
        Status(u16),
        FallbackToTp1,
    }

    fn start_mock_hub(
        repo: &str,
        revision: &str,
        commit: &str,
        primary_bytes: Vec<u8>,
        companion_sizes: Vec<(String, u64)>,
        mode: MockMode,
    ) -> MockHubServer {
        use std::io::{BufRead, BufReader, Write};
        use std::net::TcpListener;
        use std::sync::{
            Arc,
            atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
        };

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let endpoint = format!("http://{addr}");
        let bytes_sent = Arc::new(AtomicU64::new(0));
        let range_hits = Arc::new(AtomicUsize::new(0));
        let redirect_hits = Arc::new(AtomicUsize::new(0));
        let stop = Arc::new(AtomicBool::new(false));

        let repo = repo.to_owned();
        let revision = revision.to_owned();
        let commit = commit.to_owned();
        let primary_bytes = Arc::new(primary_bytes);
        let bytes_sent_bg = Arc::clone(&bytes_sent);
        let range_hits_bg = Arc::clone(&range_hits);
        let redirect_hits_bg = Arc::clone(&redirect_hits);
        let stop_bg = Arc::clone(&stop);

        let handle = std::thread::spawn(move || {
            for stream in listener.incoming() {
                if stop_bg.load(Ordering::Relaxed) {
                    break;
                }
                let Ok(mut stream) = stream else { break };
                let _ = stream.set_read_timeout(Some(std::time::Duration::from_secs(5)));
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
                let api_tp1_path = format!("/api/models/{repo}/revision/{revision}-tp1?blobs=true");
                let resolve_path = format!("/{repo}/resolve/{commit}/model.safetensors");
                let cdn_path = "/cdn/model.safetensors";

                let siblings_json = || {
                    let mut siblings = vec![serde_json::json!({
                        "rfilename": "model.safetensors",
                        "size": primary_bytes.len() as u64,
                        "lfs": { "size": primary_bytes.len() as u64 }
                    })];
                    for (name, size) in &companion_sizes {
                        siblings.push(serde_json::json!({
                            "rfilename": name,
                            "size": size,
                            "lfs": { "size": size }
                        }));
                    }
                    serde_json::json!({
                        "sha": commit,
                        "siblings": siblings
                    })
                    .to_string()
                };

                match mode {
                    MockMode::Status(code) => {
                        let resp = format!(
                            "HTTP/1.1 {code} Error\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                        );
                        let _ = stream.write_all(resp.as_bytes());
                    }
                    MockMode::FallbackToTp1 if path == api_path => {
                        let resp = "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
                        let _ = stream.write_all(resp.as_bytes());
                    }
                    MockMode::FallbackToTp1 if path == api_tp1_path => {
                        let body = siblings_json();
                        let resp = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                            body.len(),
                            body
                        );
                        let _ = stream.write_all(resp.as_bytes());
                    }
                    _ if path == api_path => {
                        let body = siblings_json();
                        let resp = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                            body.len(),
                            body
                        );
                        let _ = stream.write_all(resp.as_bytes());
                    }
                    MockMode::IgnoreRangeReturn200 if path == resolve_path => {
                        let resp = format!(
                            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            primary_bytes.len()
                        );
                        let _ = stream.write_all(resp.as_bytes());
                        // Intentionally stop if client refuses 200 OK.
                    }
                    _ if path == resolve_path => {
                        redirect_hits_bg.fetch_add(1, Ordering::Relaxed);
                        let resp = format!(
                            "HTTP/1.1 302 Found\r\nLocation: {cdn_path}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                        );
                        let _ = stream.write_all(resp.as_bytes());
                    }
                    _ if path == cdn_path => {
                        let total = primary_bytes.len() as u64;
                        let Some(range) = range_hdr.as_deref().and_then(|h| h.strip_prefix("bytes=")) else {
                            let resp = "HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
                            let _ = stream.write_all(resp.as_bytes());
                            continue;
                        };
                        let (s, e) = range.split_once('-').unwrap();
                        let start: u64 = s.parse().unwrap();
                        let end: u64 = e.parse::<u64>().unwrap().min(total - 1);
                        let slice = &primary_bytes[start as usize..=end as usize];
                        range_hits_bg.fetch_add(1, Ordering::Relaxed);
                        bytes_sent_bg.fetch_add(slice.len() as u64, Ordering::Relaxed);
                        let header = format!(
                            "HTTP/1.1 206 Partial Content\r\nAccept-Ranges: bytes\r\nContent-Range: bytes {start}-{end}/{total}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            slice.len()
                        );
                        let _ = stream.write_all(header.as_bytes());
                        let _ = stream.write_all(slice);
                    }
                    _ => {
                        let resp = "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
                        let _ = stream.write_all(resp.as_bytes());
                    }
                }
            }
        });

        MockHubServer {
            endpoint,
            bytes_sent,
            range_hits,
            redirect_hits,
            stop,
            handle: Some(handle),
        }
    }

    fn repack_primary_with_large_tokenizer(core_dir: &Path, tokenizer_bytes: usize) -> Vec<u8> {
        use flare_helios::core::{container, reader};

        let metadata = reader::Metadata::open(core_dir).unwrap();
        let mut out = Vec::new();
        let mut writer = container::Writer::new(&mut out, container::PAYLOAD_FORMAT).unwrap();
        writer
            .add(
                reader::MANIFEST,
                metadata.envelope.len() as u64,
                container::Source::Bytes(metadata.envelope.clone()),
            )
            .unwrap();
        let locations = prost::Message::encode_to_vec(&metadata.locations);
        writer
            .add(
                reader::LOCATIONS,
                locations.len() as u64,
                container::Source::Bytes(locations),
            )
            .unwrap();
        writer
            .add(
                "frontend.tokenizer",
                tokenizer_bytes as u64,
                container::Source::Zero(tokenizer_bytes as u64),
            )
            .unwrap();
        writer.finish().unwrap();
        out
    }

    fn topology_and_selection(
        args: &Run,
        devices: Vec<DeviceCapability>,
    ) -> (CapabilitySelection, GpuTopology) {
        let topology = GpuTopology {
            gpus: devices
                .iter()
                .enumerate()
                .map(|(i, d)| VisibleGpu {
                    ordinal: i as i32,
                    architecture: d.architecture,
                    memory_class: d.memory_class,
                    platform: None,
                    free_bytes: d.memory.free,
                    total_bytes: d.memory.total,
                })
                .collect(),
            nvlink_pairs: vec![],
        };
        let selection = CapabilitySelection {
            devices,
            host_ram: Some(MemorySnapshot {
                free: 16 << 30,
                total: 32 << 30,
            }),
            options: args.load_options(),
        };
        (selection, topology)
    }

    #[test]
    fn remote_http_range_plan_matches_local_plan_and_skips_bulk_payloads() {
        let temp = tempfile::tempdir().unwrap();
        let dir = temp.path();
        let (core, profile) = signed_core(dir);
        let commit = "0123456789abcdef0123456789abcdef01234567";
        let companion_size = 12_345_678_900u64;
        let graph_size = 4096u64;
        let metadata = flare_helios::core::reader::Metadata::open(&core).unwrap();
        let companion_sizes: Vec<(String, u64)> = metadata
            .locations
            .locations
            .iter()
            .filter(|loc| !loc.file.is_empty())
            .map(|loc| {
                let size = if loc.file == "weights/layer-000.safetensors" {
                    companion_size
                } else {
                    graph_size
                };
                (loc.file.clone(), size)
            })
            .collect();
        let expected_companions: u64 = companion_sizes.iter().map(|(_, s)| *s).sum();
        let expected_files = 1 + companion_sizes.len();
        // Include a 2 MiB tokenizer tensor to verify Range requests skip non-metadata payloads.
        let primary_bytes = repack_primary_with_large_tokenizer(&core, 2 << 20);
        let primary_size = primary_bytes.len() as u64;
        let server = start_mock_hub(
            "org/test-remote",
            "gb202",
            commit,
            primary_bytes,
            companion_sizes,
            MockMode::NormalRange,
        );

        let config = Configuration::default();
        let devices = vec![device([8, 6], false), device([12, 0], false)];
        let local_report = plan(
            arguments(dir, &core, &profile, &config, &["--memory-limit", "10G"]),
            &config,
            devices.clone(),
        )
        .unwrap();

        let fetched = flare::hub::fetch_remote_metadata_at(
            &server.endpoint,
            "org/test-remote",
            "gb202",
            1,
            None,
            None,
        )
        .unwrap();
        let transferred = server.bytes_sent.load(std::sync::atomic::Ordering::Relaxed);
        assert!(
            transferred < 128 * 1024,
            "expected metadata-only Range transfer << 2 MiB primary, got {transferred} bytes"
        );
        assert_eq!(fetched.metadata_bytes_transferred, transferred);
        assert_eq!(
            server.redirect_hits.load(std::sync::atomic::Ordering::Relaxed),
            1,
            "signed CDN redirect URL must be cached across range requests"
        );
        assert!(server.range_hits.load(std::sync::atomic::Ordering::Relaxed) >= 1);

        let (remote_args, remote_matches) = arguments(
            dir,
            Path::new("org/test-remote@gb202"),
            &profile,
            &config,
            &["--memory-limit", "10G"],
        );
        let resolved_id = resolve_remote_identity(&fetched, &remote_args).unwrap();
        let catalog = VerifiedCore::authenticate_metadata_catalog(
            &fetched.manifest,
            fetched.body_store(),
            &resolved_id.profiles,
        )
        .unwrap();
        let (selection, topology) = topology_and_selection(&remote_args, devices);
        let remote_report = resolve_remote(
            remote_args,
            &config,
            &remote_matches,
            &fetched,
            &catalog,
            selection,
            Some(&topology),
        )
        .unwrap();

        let local_json = serde_json::to_value(&local_report).unwrap();
        let remote_json = serde_json::to_value(&remote_report).unwrap();
        // Exact parity across sizing, placement, candidates, ranks, and estimates.
        for field in [
            "model",
            "deployment",
            "mode",
            "tensor_parallel",
            "placement",
            "visible_gpu_count",
            "deployment_candidates",
            "ranks",
            "estimates",
            "max_sequence_tokens",
            "prepared_concurrency",
            "memory_limit",
            "kv_cache_limit",
            "kv_cache_extend",
        ] {
            assert_eq!(
                remote_json[field], local_json[field],
                "local vs remote mismatch on field {field}"
            );
        }
        assert_eq!(remote_json["source"]["remote"], true);
        assert_eq!(remote_json["source"]["repository"], "org/test-remote");
        assert_eq!(remote_json["source"]["revision"], "gb202");
        assert_eq!(remote_json["source"]["commit"], commit);
        assert_eq!(
            remote_json["source"]["download_bytes"],
            primary_size + expected_companions
        );
        assert_eq!(remote_json["source"]["download_files"], expected_files);
        assert_eq!(
            remote_json["source"]["metadata_bytes_transferred"],
            transferred
        );
        let rendered = remote_report.to_string();
        assert!(rendered.contains("remote core"), "{rendered}");
        assert!(rendered.contains("Remote Hub"), "{rendered}");
        assert!(
            rendered.contains(&format!("download ({expected_files} files)")),
            "{rendered}"
        );
        assert!(!dir.join("trust.toml").exists());
        assert!(!dir.join("cache").exists());
    }

    #[test]
    fn remote_http_range_reads_externalized_body_tensors_and_verifies_signatures() {
        use flare_helios::core::{container, protection, reader};
        use ring::signature::{Ed25519KeyPair, KeyPair};

        let temp = tempfile::tempdir().unwrap();
        let dir = temp.path();
        let (core, _) = signed_core(dir);
        let orig_meta = reader::Metadata::open(&core).unwrap();
        let orig_env = protection::envelope(&orig_meta.envelope).unwrap();

        // Re-sign the exact same CoreBody/DeploymentBody/RankBody with inline_limit = 1
        // so DeploymentBody and RankBody spill into external zstd `flare.body.<sha256>` tensors.
        let pkcs8 = Ed25519KeyPair::generate_pkcs8(&ring::rand::SystemRandom::new()).unwrap();
        let key = Ed25519KeyPair::from_pkcs8(pkcs8.as_ref()).unwrap();
        let public_key: [u8; 32] = key.public_key().as_ref().try_into().unwrap();
        let publisher = flare_helios::runtime_core::Publisher {
            name: "External Body Signer".into(),
            namespace: "local-development".into(),
            public_key,
            development: true,
        };
        let profile = dir.join("ext-publisher.json");
        std::fs::write(&profile, serde_json::to_vec(&vec![publisher]).unwrap()).unwrap();

        let mut builder = protection::EnvelopeBuilder::new(
            orig_env.core_body.clone(),
            public_key,
            orig_env.core_id.as_slice().try_into().unwrap(),
        )
        .unwrap()
        .with_inline_limit(1);
        for dep in &orig_env.deployments {
            builder.deployment(dep.index, dep.body.clone()).unwrap();
        }
        for rank in &orig_env.ranks {
            builder
                .rank(rank.deployment, rank.rank, rank.body.clone())
                .unwrap();
        }
        let signed = builder.sign_envelope(&key).unwrap();
        assert!(
            !signed.external_bodies.is_empty(),
            "expected externalized zstd body tensors"
        );

        let mut primary_bytes = Vec::new();
        let mut writer = container::Writer::new(&mut primary_bytes, container::PAYLOAD_FORMAT).unwrap();
        writer
            .add(
                reader::MANIFEST,
                signed.manifest.len() as u64,
                container::Source::Bytes(signed.manifest.clone()),
            )
            .unwrap();
        let locations = prost::Message::encode_to_vec(&orig_meta.locations);
        writer
            .add(
                reader::LOCATIONS,
                locations.len() as u64,
                container::Source::Bytes(locations),
            )
            .unwrap();
        for (digest, bytes) in &signed.external_bodies {
            writer
                .add(
                    &reader::external_body_tensor(digest),
                    bytes.len() as u64,
                    container::Source::Bytes(bytes.clone()),
                )
                .unwrap();
        }
        writer
            .add(
                "frontend.tokenizer",
                2 << 20,
                container::Source::Zero(2 << 20),
            )
            .unwrap();
        writer.finish().unwrap();

        let commit = "abcdef0123456789abcdef0123456789abcdef01";
        let companion_sizes: Vec<(String, u64)> = orig_meta
            .locations
            .locations
            .iter()
            .filter(|loc| !loc.file.is_empty())
            .map(|loc| (loc.file.clone(), 4096u64))
            .collect();
        let server = start_mock_hub(
            "org/ext-bodies",
            "gb202",
            commit,
            primary_bytes,
            companion_sizes,
            MockMode::NormalRange,
        );
        let fetched = flare::hub::fetch_remote_metadata_at(
            &server.endpoint,
            "org/ext-bodies",
            "gb202",
            1,
            None,
            None,
        )
        .unwrap();
        assert_eq!(fetched.external_body_count, signed.external_bodies.len());
        assert!(fetched.metadata_bytes_transferred < 128 * 1024);

        let config = Configuration::default();
        let (args, matches) = arguments(dir, Path::new("org/ext-bodies@gb202"), &profile, &config, &[]);
        let resolved_id = resolve_remote_identity(&fetched, &args).unwrap();
        let catalog = VerifiedCore::authenticate_metadata_catalog(
            &fetched.manifest,
            fetched.body_store(),
            &resolved_id.profiles,
        )
        .unwrap();
        let (selection, topology) = topology_and_selection(&args, vec![device([12, 0], false)]);
        let report = resolve_remote(
            args,
            &config,
            &matches,
            &fetched,
            &catalog,
            selection,
            Some(&topology),
        )
        .unwrap();
        assert_eq!(report.deployment.as_deref(), Some("test-tp1"));
        assert!(report.estimates.is_some());
    }

    #[test]
    fn remote_http_range_errors_fail_closed_on_404_401_no_range_and_bad_signatures() {
        let temp = tempfile::tempdir().unwrap();
        let dir = temp.path();
        let (core, profile) = signed_core(dir);
        let commit = "1111111111111111111111111111111111111111";
        let primary_bytes = repack_primary_with_large_tokenizer(&core, 1 << 20);

        // 404 Not Found
        let s404 = start_mock_hub(
            "org/missing",
            "gb202",
            commit,
            primary_bytes.clone(),
            vec![],
            MockMode::Status(404),
        );
        let err = flare::hub::fetch_remote_metadata_at(
            &s404.endpoint,
            "org/missing",
            "gb202",
            1,
            None,
            None,
        )
        .err()
        .unwrap()
        .to_string();
        assert!(err.contains("404"), "{err}");

        // 401 Unauthorized / 403 Forbidden (private/gated)
        for status in [401u16, 403u16] {
            let s_auth = start_mock_hub(
                "org/gated",
                "gb202",
                commit,
                primary_bytes.clone(),
                vec![],
                MockMode::Status(status),
            );
            let err = flare::hub::fetch_remote_metadata_at(
                &s_auth.endpoint,
                "org/gated",
                "gb202",
                1,
                None,
                None,
            )
            .err()
            .unwrap()
            .to_string();
            assert!(err.contains(&status.to_string()), "{err}");
            assert!(err.contains("HF_TOKEN"), "{err}");
        }

        // Range unsupported (HTTP 200 OK): refuses to download full payload
        let s200 = start_mock_hub(
            "org/no-range",
            "gb202",
            commit,
            primary_bytes.clone(),
            vec![],
            MockMode::IgnoreRangeReturn200,
        );
        let err = flare::hub::fetch_remote_metadata_at(
            &s200.endpoint,
            "org/no-range",
            "gb202",
            1,
            None,
            None,
        )
        .err()
        .unwrap()
        .to_string();
        assert!(err.contains("200") && err.contains("206"), "{err}");
        assert_eq!(s200.bytes_sent.load(std::sync::atomic::Ordering::Relaxed), 0);

        // Platform revision fallback (gb202 -> gb202-tp1)
        let s_fb = start_mock_hub(
            "org/fallback",
            "gb202",
            commit,
            primary_bytes.clone(),
            vec![],
            MockMode::FallbackToTp1,
        );
        let fetched = flare::hub::fetch_remote_metadata_at(
            &s_fb.endpoint,
            "org/fallback",
            "gb202",
            1,
            None,
            None,
        )
        .unwrap();
        assert_eq!(fetched.revision, "gb202-tp1");

        // Missing companion files in remote revision must fail closed during closure estimation.
        let config = Configuration::default();
        let (args, matches) = arguments(dir, Path::new("org/fallback@gb202"), &profile, &config, &[]);
        let resolved_missing = resolve_remote_identity(&fetched, &args).unwrap();
        let catalog_missing = VerifiedCore::authenticate_metadata_catalog(
            &fetched.manifest,
            fetched.body_store(),
            &resolved_missing.profiles,
        )
        .unwrap();
        let (selection, topology) = topology_and_selection(&args, vec![device([12, 0], false)]);
        let err = resolve_remote(
            args,
            &config,
            &matches,
            &fetched,
            &catalog_missing,
            selection,
            Some(&topology),
        )
        .err()
        .expect("missing companion files in remote revision must fail closed")
        .to_string();
        assert!(err.contains("missing companion file"), "{err}");

        // Tampered Ed25519 signature must fail closed (either at catalog or deployment/rank verify).
        let mut tampered = fetched;
        let last = tampered.manifest.len() - 1;
        tampered.manifest[last] ^= 0xff;
        let (args, matches) = arguments(dir, Path::new("org/fallback@gb202"), &profile, &config, &[]);
        let resolved_id = resolve_remote_identity(&tampered, &args);
        if let Ok(resolved) = resolved_id {
            let err = match VerifiedCore::authenticate_metadata_catalog(
                &tampered.manifest,
                tampered.body_store(),
                &resolved.profiles,
            ) {
                Ok(catalog) => {
                    let (selection, topology) =
                        topology_and_selection(&args, vec![device([12, 0], false)]);
                    resolve_remote(
                        args,
                        &config,
                        &matches,
                        &tampered,
                        &catalog,
                        selection,
                        Some(&topology),
                    )
                    .err()
                    .expect("tampered manifest signature must be rejected")
                    .to_string()
                }
                Err(err) => err.to_string(),
            };
            assert!(
                err.contains("signature") || err.contains("invalid") || err.contains("envelope"),
                "{err}"
            );
        }

        // Untrusted / empty publisher profile must fail closed
        let empty_profile = dir.join("empty-pub.json");
        std::fs::write(&empty_profile, "[]").unwrap();
        let fetched_valid = flare::hub::fetch_remote_metadata_at(
            &s_fb.endpoint,
            "org/fallback",
            "gb202",
            1,
            None,
            None,
        )
        .unwrap();
        let (args, _) =
            arguments(dir, Path::new("org/fallback@gb202"), &empty_profile, &config, &[]);
        let resolved_empty = resolve_remote_identity(&fetched_valid, &args).unwrap();
        let err = VerifiedCore::authenticate_metadata_catalog(
            &fetched_valid.manifest,
            fetched_valid.body_store(),
            &resolved_empty.profiles,
        )
        .err()
        .expect("unknown publisher key must fail closed")
        .to_string();
        assert!(err.contains("publisher"), "{err}");
    }

    #[test]
    fn try_local_core_surfaces_offline_missing_bad_flags_and_corrupted_cache() {
        let temp = tempfile::tempdir().unwrap();
        let dir = temp.path();
        let (core, profile) = signed_core(dir);
        let config = Configuration::default();
        let mut progress = StartupProgress::silent();

        let online_arguments = |core: &Path, flags: &[&str]| {
            let store = dir.join("trust.toml");
            let cache = dir.join("cache");
            let matches = Cli::command()
                .try_get_matches_from(
                    [
                        "flare",
                        "plan",
                        core.to_str().unwrap(),
                        "--json",
                        "--publisher-keys",
                        profile.to_str().unwrap(),
                        "--trust-store",
                        store.to_str().unwrap(),
                        "--core-cache",
                        cache.to_str().unwrap(),
                    ]
                    .into_iter()
                    .chain(flags.iter().copied()),
                )
                .unwrap();
            let mut cli = Cli::from_arg_matches(&matches).unwrap();
            config.apply(&mut cli, &matches, dir).unwrap();
            let Command::Plan(plan) = cli.command else {
                panic!("expected a plan")
            };
            plan.into_run()
        };

        // Invalid --filename must fail immediately instead of falling back to remote network calls.
        let bad_filename_args = online_arguments(
            Path::new("org/bad-filename@gb202"),
            &["--filename", "README.md"],
        );
        let err = try_local_core(&bad_filename_args, &mut progress)
            .err()
            .expect("invalid --filename must not fall back to remote planning")
            .to_string();
        assert!(err.contains("--filename"), "{err}");

        // Uncached Hub repository with valid flags returns PlanCoreTarget::Remote without
        // creating cache root, carrying resolved HubOptions for reuse by remote_metadata.
        let uncached_args = online_arguments(Path::new("org/uncached-valid@gb202"), &[]);
        match try_local_core(&uncached_args, &mut progress).unwrap() {
            PlanCoreTarget::Remote { source, .. } => {
                assert_eq!(source, "org/uncached-valid@gb202");
            }
            PlanCoreTarget::Local(..) => panic!("expected remote fallback for uncached Hub repo"),
        }
        assert!(!dir.join("cache").exists());

        // --offline on an uncached Hub repository must fail immediately without remote fallback.
        let (offline_args, _) = arguments(
            dir,
            Path::new("org/uncached-offline@gb202"),
            &profile,
            &config,
            &["--offline"],
        );
        let err = try_local_core(&offline_args, &mut progress)
            .err()
            .expect("--offline must reject an uncached Hub repo")
            .to_string();
        assert!(err.contains("not available in the Flare cache"), "{err}");

        // Corrupted/mismatched cached envelope binding must surface immediately instead of
        // silently falling back to the network.
        let cache_root = dir.join("cache");
        let store = flare_helios::core::cache::Root::open(&cache_root).unwrap();
        let publishers: Vec<flare_helios::runtime_core::Publisher> =
            serde_json::from_slice(&std::fs::read(&profile).unwrap()).unwrap();
        let source = flare_helios::core::cache::CoreSource::open(
            &core,
            &publishers,
            flare_helios::core::protection::Selection::Deployment {
                deployment: 0,
                rank: None,
            },
        )
        .unwrap();
        let model_key = flare_helios::core::cache::model_key("test-model").unwrap();
        let installed = store
            .install_core_staged(source, &model_key, "entry-tp1")
            .unwrap();
        let wrong_envelope = [0xAAu8; 32];
        let tampered_args = online_arguments(Path::new("org/tampered@gb202"), &[]);
        crate::hub::remember_download(
            &cache_root,
            "org/tampered",
            "gb202",
            "0123456789abcdef0123456789abcdef01234567",
            "model.safetensors",
            &tampered_args.hub,
            0,
            &installed,
            wrong_envelope,
        )
        .unwrap();
        let err = try_local_core(&tampered_args, &mut progress)
            .err()
            .expect("tampered cached envelope binding must not be swallowed")
            .to_string();
        assert!(
            err.contains("does not match the signed envelope"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn zero_kv_encode_plan_strips_kv_and_prefix_cache_flags_on_discrete_and_unified_gpus() {
        let temp = tempfile::tempdir().unwrap();
        let dir = temp.path();
        let (core, profile, _, _) =
            crate::hub::tests::publish_fixture(dir, "encode-tp1", "sm120", "org/encode", |req| {
                req.core.sampling_defaults = None;
                let dep = &mut req.deployments[0];
                let contract = dep.body.contract.as_mut().unwrap();
                contract.max_active = Some(8);
                contract.max_sequence_tokens = 8192;
                contract.prefill_chunk_size = 0;
                contract.pages = 0;
                contract.state_rows = 0;
                contract.snapshots = 0;
                contract.page_tokens = 0;
                contract.model_contract = Some(wire::ModelContract {
                    vocabulary: 256,
                    graphs: vec![wire::GraphContract {
                        graph: "encode".into(),
                        kind: wire::GraphOperation::Encode as i32,
                        inputs: vec![wire::ValueBinding {
                            buffer: "token_ids".into(),
                            source: wire::ValueSource::PromptToken as i32,
                            indexing: wire::InputIndexing::PackedToken as i32,
                            ..Default::default()
                        }],
                        outputs: vec![wire::OutputBinding {
                            buffer: "embedding_out".into(),
                            kind: wire::OutputKind::EmbeddingF32 as i32,
                            default_variant: true,
                            ..Default::default()
                        }],
                        state_rows_per_request: 0,
                        ..Default::default()
                    }],
                    ..Default::default()
                });
                dep.ranks[0].body.graphs[0].name = "encode".into();
                dep.ranks[0].body.execution = Some(wire::Execution {
                    max_active: 8,
                    graphs: vec![wire::ExecutionGraph {
                        name: "encode".into(),
                        kind: "encode".into(),
                        batch_capacity: 8,
                        token_capacity: 512,
                        packed_token_capacity: 4096,
                        ..Default::default()
                    }],
                    ..Default::default()
                });
            });
        let config = Configuration::default();
        let disk_dir = dir.join("pcache");
        let flags = [
            "--kv-cache-limit",
            "context",
            "--kv-cache-extend",
            "ram",
            "--lossless-kv-compression",
            "gpu",
            "--prefix-cache-memory",
            "64G",
            "--prefix-cache-disk",
            disk_dir.to_str().unwrap(),
        ];
        for integrated in [false, true] {
            let preview = plan(
                arguments(dir, &core, &profile, &config, &flags),
                &config,
                vec![device([12, 0], integrated)],
            )
            .expect("zero-KV plan must ignore KV and prefix-cache flags");
            assert!(!preview.prefix_cache.enabled);
            assert_eq!(preview.prefix_cache.memory_bytes, None);
            assert!(!preview.prefix_cache.disk);
            assert_eq!(preview.prefix_cache.compression, "off");
            assert_eq!(preview.kv_cache_limit, "auto");
            assert_eq!(preview.kv_cache_extend, "auto");
            assert_eq!(preview.setting_sources.get("kv_cache_limit"), Some(&"auto"));
            assert_eq!(preview.setting_sources.get("kv_cache_extend"), Some(&"auto"));
            assert_eq!(
                preview.setting_sources.get("prefix_cache_memory"),
                Some(&"default")
            );
            assert_eq!(
                preview.setting_sources.get("lossless_kv_compression"),
                Some(&"default")
            );
            let estimates = preview.estimates.expect("zero-KV core produces estimates");
            assert_eq!(estimates.memory.prefix_host_bytes, 0);
            assert_eq!(estimates.memory.prefix_device_bytes_per_rank, 0);
            assert_eq!(estimates.preferred_kv_tokens, None);
            assert_eq!(estimates.effective_kv_limit, None);
            assert_eq!(estimates.effective_kv_extension, "no KV cache");
            assert_eq!(estimates.device_kv_tokens, 0);
            assert_eq!(estimates.host_kv_tokens, 0);
        }
    }
}
