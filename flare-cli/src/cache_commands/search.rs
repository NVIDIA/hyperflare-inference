// SPDX-License-Identifier: Apache-2.0
//! Browse the public Hub catalog without opening the local core cache.

use crate::{
    cli::ModelSearch,
    hardware::{detect_hub_plan_isolated, probe_capabilities_isolated},
    inspect::{Canvas, bytes, text, thousands},
};
use flare::catalog::{self, CatalogEntry, PublishedBuild, Topology};
use flare_helios::runtime_core::policy::{VisibleGpu, plan_hub_hardware};
use serde_json::{Value, json};

fn selected_platform(gpus: &[VisibleGpu], ordinals: &[i32]) -> Result<&'static str, String> {
    plan_hub_hardware(gpus, Some(ordinals))
        .map(|plan| plan.platform)
        .map_err(|error| error.replace("--revision", "--platform"))
}

fn target_platform(args: &ModelSearch) -> Result<Option<String>, Box<dyn std::error::Error>> {
    if let Some(platform) = &args.platform {
        return Ok(Some(platform.clone()));
    }
    if !args.gpus.is_empty() {
        crate::environment::visibility(&args.gpus, None)?;
        let probe = probe_capabilities_isolated(&[])?;
        let topology = probe
            .topology
            .ok_or_else(|| {
                probe.probe_error.unwrap_or_else(|| {
                    "Cannot identify the selected GPUs. Specify --platform instead of --gpus."
                        .into()
                })
            })?
            .to_policy();
        return Ok(Some(
            selected_platform(&topology.gpus, &args.gpus)?.to_owned(),
        ));
    }
    match detect_hub_plan_isolated(None) {
        Ok(plan) => Ok(Some(plan.platform)),
        Err(_) if args.tensor_parallel.is_none() => Ok(None),
        Err(_) => Err(
            "Select a GPU platform with --platform or --gpus for a tensor-parallel search.".into(),
        ),
    }
}

pub(super) fn run(args: ModelSearch, plain: bool) -> Result<(), Box<dyn std::error::Error>> {
    let query = args.query.as_deref().unwrap_or_default().trim();
    let platform = target_platform(&args)?;
    let tp = args
        .tensor_parallel
        .map_or(args.gpus.len().max(1) as u32, |n| n.get());
    let entries = match platform.as_deref() {
        Some(platform) => catalog::search_for_tensor_parallel(query, platform, tp),
        None => catalog::search(query),
    }
    .map_err(|error| format!("Hugging Face search failed: {error}"))?;
    let results = report(query, platform.as_deref(), tp, args.all, &entries);
    if args.json {
        println!("{}", serde_json::to_string_pretty(&results)?);
    } else {
        print!("{}", render(&results, Canvas::terminal(plain)));
    }
    Ok(())
}

fn availability(
    entry: &CatalogEntry,
    tp: u32,
    target: Option<Topology>,
) -> (bool, &'static str, &'static str) {
    if tp == 1 {
        let status = match entry.published_build {
            PublishedBuild::SingleGpu => "single_gpu",
            PublishedBuild::Unavailable(_) => "unavailable",
            PublishedBuild::Unknown => "unknown",
        };
        return (
            entry.published_build == PublishedBuild::SingleGpu,
            status,
            entry.published_build.reason(),
        );
    }
    if let Some(target) = target
        && entry.lists_deployment(tp, target)
    {
        return match target {
            Topology::SingleHost => (true, "single_host", "Local TP build listed"),
            Topology::MultiHost => (true, "multi_host", "Multi-host TP build listed"),
        };
    }
    let unknown = entry
        .deployments
        .iter()
        .any(|d| d.tensor_parallel == tp && d.topology.is_none());
    if unknown {
        (
            false,
            "unknown",
            "Rank count matches but host topology is unknown",
        )
    } else if entry.deployments.is_empty() {
        match entry.published_build {
            PublishedBuild::Unavailable(reason) => (false, "unavailable", reason),
            _ => (false, "unknown", "TP deployments unknown"),
        }
    } else {
        (false, "unavailable", "No matching TP deployment listed")
    }
}

fn report(
    query: &str,
    platform: Option<&str>,
    tp: u32,
    all: bool,
    entries: &[CatalogEntry],
) -> Value {
    let target = platform.map(|platform| Topology::for_search(platform, tp));
    let filtered = target.is_some() && !all;
    let models: Vec<_> = entries
        .iter()
        .filter_map(|entry| {
            let (matches, status, reason) = availability(entry, tp, target);
            if filtered && !matches {
                return None;
            }
            Some(json!({
                "id": entry.id,
                "downloads": entry.downloads,
                "base_model": entry.base_model,
                "task": entry.task,
                "license": entry.license,
                "quantization": entry.quantization,
                "context_tokens": entry.context_tokens,
                "parameter_count": entry.parameter_count,
                "hardware": entry.hardware,
                "published_build": status,
                "reason": reason,
                "deployments": entry.deployments,
                "revision": entry.revision,
                "revision_commit": entry.revision_commit,
                "revision_updated_at": entry.revision_updated_at,
                "revision_bytes": entry.revision_bytes,
            }))
        })
        .collect();
    json!({
        "query": query,
        "platform": platform,
        "single_gpu_only": filtered && tp == 1,
        "tensor_parallel": platform.map(|_| tp),
        "topology": target,
        "filtered": filtered,
        "metadata": "unverified",
        "hidden": entries.len() - models.len(),
        "models": models,
    })
}

fn render(results: &Value, mut output: Canvas) -> String {
    output.heading("Flare cores on Hugging Face");
    let models = results["models"].as_array().unwrap();
    let hidden = results["hidden"].as_u64().unwrap() as usize;
    if models.is_empty() && hidden == 0 {
        output.note("No matching repositories found in the catalog.");
        return output.finish();
    }
    let platform = results["platform"].as_str();
    if let Some(platform) = platform {
        let tp = results["tensor_parallel"].as_u64().unwrap();
        let target = match tp {
            1 => format!("Single-GPU builds for {platform}"),
            _ if results["topology"] == "multi_host" => {
                format!("TP{tp} on {tp} hosts for {platform}")
            }
            _ => format!("TP{tp} on {tp} local GPUs for {platform}"),
        };
        if results["filtered"] == true {
            output.note(&format!(
                "{target} · Showing {} of {}",
                models.len(),
                models.len() + hidden
            ));
            if hidden > 0 {
                output.note("Use --all to include unknown and unavailable builds.");
            }
        } else {
            output.note(&format!("All matches · Checking {target}"));
        }
    } else {
        output.note(
            "No unique GPU platform detected. Showing all matches. Use --platform to filter.",
        );
    }
    if models.is_empty() {
        return output.finish();
    }
    output.note("Hub metadata is unverified. Sizes cover all files in each revision.");
    for model in models {
        output.heading(&text(&model["id"]));
        let mut details = Vec::new();
        if model["revision"] != "" {
            details.push(format!("Revision {}", text(&model["revision"])));
        }
        let updated = text(&model["revision_updated_at"]);
        if !updated.is_empty() {
            let date = match updated.split_once('T') {
                Some((date, time)) if date.len() == 10 && time.ends_with('Z') => date,
                _ => &updated,
            };
            details.push(format!("Hub updated {date}"));
        }
        if let Some(size) = model["revision_bytes"].as_u64() {
            details.push(bytes(size));
        }
        if model["quantization"] != "" {
            details.push(text(&model["quantization"]));
        }
        if let Some(tokens) = model["context_tokens"].as_u64() {
            details.push(format!("{} tokens", thousands(tokens)));
        }
        details.push(format!("Downloads {}", super::count(&model["downloads"])));
        output.note(&details.join(" · "));
        if results["filtered"] != true {
            let mut build = Vec::new();
            if platform.is_some() {
                build.push(text(&model["reason"]));
            }
            // Resident and pooled deployments can have the same rank layout.
            let layouts: std::collections::BTreeSet<_> = model["deployments"]
                .as_array()
                .unwrap()
                .iter()
                .map(|deployment| {
                    let width = deployment["tensor_parallel"].as_u64().unwrap();
                    let layout = match deployment["topology"].as_str() {
                        Some("multi_host") => "multi-host",
                        Some("single_host") => "local",
                        _ => "topology unknown",
                    };
                    (width, layout)
                })
                .collect();
            build.extend(
                layouts
                    .iter()
                    .map(|(width, layout)| format!("TP{width} {layout}")),
            );
            if model["hardware"] != "" {
                build.push(format!("Platforms {}", text(&model["hardware"])));
            }
            if !build.is_empty() {
                output.note(&build.join(" · "));
            }
        }
    }
    output.finish()
}

#[cfg(test)]
mod tests {
    use super::*;
    use flare::catalog::PublishedDeployment;

    #[test]
    fn mixed_station_uses_the_selected_platform_for_tp() {
        let gpu = |ordinal, platform, architecture| VisibleGpu {
            ordinal,
            architecture,
            platform: Some(platform),
            memory_class: flare_helios::runtime_core::DeviceMemoryClass::Discrete,
            total_bytes: 0,
            free_bytes: 0,
        };
        let station = [
            gpu(0, "gb300", [10, 3]),
            gpu(1, "gb202", [12, 0]),
            gpu(2, "gb202", [12, 0]),
        ];
        let rtx = selected_platform(&station, &[2, 1]).unwrap();
        let gb300 = selected_platform(&station, &[0]).unwrap();
        assert_eq!(Topology::for_search(rtx, 2), Topology::SingleHost);
        assert_eq!(Topology::for_search(gb300, 2), Topology::MultiHost);
        assert_eq!(Topology::for_search(gb300, 1), Topology::SingleHost);
        assert!(selected_platform(&station, &[0, 2]).is_err());
        assert!(selected_platform(&station, &[3]).is_err());
    }

    #[test]
    fn tp_search_requires_both_requested_width_and_host_layout() {
        let build = |id: &str, width, layout| CatalogEntry {
            id: id.into(),
            deployments: vec![PublishedDeployment {
                id: id.into(),
                tensor_parallel: width,
                topology: layout,
            }],
            ..Default::default()
        };
        let entries = [
            build("local", 2, Some(Topology::SingleHost)),
            build("cluster", 2, Some(Topology::MultiHost)),
            build("opaque", 2, None),
            build("larger", 4, Some(Topology::MultiHost)),
        ];
        for (platform, expected, layout, title) in [
            ("gb202", "local", "single_host", "2 local GPUs"),
            ("gb10", "cluster", "multi_host", "2 hosts"),
            ("gb10b", "cluster", "multi_host", "2 hosts"),
            ("ga10b", "cluster", "multi_host", "2 hosts"),
            ("gb300", "cluster", "multi_host", "2 hosts"),
        ] {
            let filtered = report("", Some(platform), 2, false, &entries);
            assert_eq!(filtered["hidden"], 3);
            assert_eq!(filtered["single_gpu_only"], false);
            assert_eq!(filtered["topology"], layout);
            assert_eq!(filtered["models"][0]["id"], expected);
            assert_eq!(filtered["models"][0]["published_build"], layout);
            assert!(render(&filtered, Canvas::sized(80, false)).contains(title));
        }
        let all = report("", Some("gb10"), 2, true, &entries);
        assert_eq!(all["hidden"], 0);
        assert_eq!(all["models"][0]["published_build"], "unavailable");
        assert_eq!(all["models"][2]["published_build"], "unknown");
        assert_eq!(all["models"][3]["published_build"], "unavailable");
        let plain = render(&all, Canvas::sized(80, false));
        assert!(plain.contains("TP2 multi-host"));
        assert!(plain.contains("TP4 multi-host"));
    }

    #[test]
    fn filtering_uses_the_published_build_even_when_revisions_share_a_platform() {
        let single = CatalogEntry {
            id: "publisher/core".into(),
            hardware: "GB10".into(),
            revision: "gb10-tp1".into(),
            revision_updated_at: "2026-11-05T18:06:29.000Z".into(),
            revision_bytes: Some(1 << 30),
            context_tokens: Some(32768),
            published_build: PublishedBuild::SingleGpu,
            ..Default::default()
        };
        let multi = CatalogEntry {
            id: "publisher/core-multi".into(),
            hardware: "GB10".into(),
            revision: "gb10".into(),
            published_build: PublishedBuild::Unavailable("Only multi-GPU deployments listed"),
            ..Default::default()
        };
        let entries = [
            multi,
            single,
            CatalogEntry {
                id: "publisher/core-unknown".into(),
                ..Default::default()
            },
        ];
        let filtered = report("core", Some("gb10"), 1, false, &entries);
        assert_eq!(filtered["metadata"], "unverified");
        assert_eq!(filtered["hidden"], 2);
        assert_eq!(filtered["models"].as_array().unwrap().len(), 1);
        let model = &filtered["models"][0];
        assert_eq!(model["id"], "publisher/core");
        assert_eq!(model["published_build"], "single_gpu");
        assert_eq!(model["revision"], "gb10-tp1");
        assert_eq!(model["revision_updated_at"], "2026-11-05T18:06:29.000Z");
        assert_eq!(model["revision_bytes"], 1 << 30);
        let plain = render(&filtered, Canvas::sized(80, false));
        assert!(plain.contains("Revision gb10-tp1 · Hub updated 2026-11-05"));
        assert!(!plain.contains("18:06:29"));
        assert!(plain.contains("32,768 tokens"));
        assert!(plain.contains("--all"));
        assert!(!plain.contains("core-multi"));

        let all = report("core", Some("gb10"), 1, true, &entries);
        assert_eq!(all["hidden"], 0);
        assert_eq!(all["models"][0]["published_build"], "unavailable");
        assert_eq!(all["models"][1], *model);
        assert_eq!(all["models"][2]["published_build"], "unknown");
        let plain = render(&all, Canvas::sized(80, false));
        assert_eq!(plain.matches("Hub updated").count(), 1);
        assert!(plain.contains("Only multi-GPU deployments listed"));
        assert!(plain.contains("Single-GPU support unknown"));
    }

    #[test]
    fn missing_platform_preserves_candidates_and_escapes_hub_text() {
        let entries = [CatalogEntry {
            id: "publisher/core".into(),
            revision: "gb202-\x1b[2J\n".into(),
            hardware: "GB202".into(),
            ..Default::default()
        }];
        let results = report("", None, 1, false, &entries);
        assert!(results["platform"].is_null());
        assert_eq!(results["single_gpu_only"], false);
        assert_eq!(results["models"][0]["revision"], entries[0].revision);
        let plain = render(&results, Canvas::sized(80, false));
        assert!(plain.contains("--platform"));
        assert!(plain.contains("publisher/core"));
        assert!(plain.contains(r"gb202-\u{1b}[2J\n"));
        assert!(!plain.contains('\x1b'));

        let filtered = report("", Some("gb10"), 1, false, &entries);
        assert_eq!(filtered["models"], json!([]));
        assert!(render(&filtered, Canvas::sized(80, false)).contains("--all"));
        let empty = report("absent", Some("gb10"), 1, false, &[]);
        assert!(render(&empty, Canvas::sized(80, false)).contains("No matching repositories"));
    }
}
