// SPDX-License-Identifier: Apache-2.0
//! Browse the public Hub catalog without opening the local core cache.

use crate::{
    cli::ModelSearch,
    hardware::detect_hub_plan_isolated,
    inspect::{Canvas, bytes, text, thousands},
};
use flare::catalog::{self, CatalogEntry, PublishedBuild};
use serde_json::{Value, json};

pub(super) fn run(args: ModelSearch, plain: bool) -> Result<(), Box<dyn std::error::Error>> {
    let query = args.query.as_deref().unwrap_or_default().trim();
    let platform = args.platform.or_else(|| {
        detect_hub_plan_isolated(None)
            .ok()
            .map(|plan| plan.platform)
    });
    let entries = catalog::search_for_hardware(query, platform.as_deref())
        .map_err(|error| format!("Hugging Face search failed: {error}"))?;
    let results = report(query, platform.as_deref(), args.all, &entries);
    if args.json {
        println!("{}", serde_json::to_string_pretty(&results)?);
    } else {
        print!("{}", render(&results, Canvas::terminal(plain)));
    }
    Ok(())
}

fn report(query: &str, platform: Option<&str>, all: bool, entries: &[CatalogEntry]) -> Value {
    let single_gpu_only = platform.is_some() && !all;
    let models: Vec<_> = entries
        .iter()
        .filter(|entry| !single_gpu_only || entry.published_build == PublishedBuild::SingleGpu)
        .map(|entry| {
            let status = match entry.published_build {
                PublishedBuild::SingleGpu => "single_gpu",
                PublishedBuild::Unavailable(_) => "unavailable",
                PublishedBuild::Unknown => "unknown",
            };
            json!({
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
                "reason": entry.published_build.reason(),
                "revision": entry.revision,
                "revision_commit": entry.revision_commit,
                "revision_updated_at": entry.revision_updated_at,
                "revision_bytes": entry.revision_bytes,
            })
        })
        .collect();
    json!({
        "query": query,
        "platform": platform,
        "single_gpu_only": single_gpu_only,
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
    match platform {
        Some(platform) if results["single_gpu_only"] == true => {
            output.note(&format!(
                "Single-GPU builds for {platform} · Showing {} of {}",
                models.len(),
                models.len() + hidden
            ));
            if hidden > 0 {
                output.note("Use --all to include unknown and unavailable builds.");
            }
        }
        Some(platform) => output.note(&format!(
            "All matches · Single-GPU availability for {platform}"
        )),
        None => output.note(
            "No unique GPU platform detected. Showing all matches. Use --platform to filter.",
        ),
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
        if results["single_gpu_only"] != true {
            let mut build = Vec::new();
            if platform.is_some() {
                build.push(text(&model["reason"]));
            }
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
        let filtered = report("core", Some("gb10"), false, &entries);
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

        let all = report("core", Some("gb10"), true, &entries);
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
        let results = report("", None, false, &entries);
        assert!(results["platform"].is_null());
        assert_eq!(results["single_gpu_only"], false);
        assert_eq!(results["models"][0]["revision"], entries[0].revision);
        let plain = render(&results, Canvas::sized(80, false));
        assert!(plain.contains("--platform"));
        assert!(plain.contains("publisher/core"));
        assert!(plain.contains(r"gb202-\u{1b}[2J\n"));
        assert!(!plain.contains('\x1b'));

        let filtered = report("", Some("gb10"), false, &entries);
        assert_eq!(filtered["models"], json!([]));
        assert!(render(&filtered, Canvas::sized(80, false)).contains("--all"));
        let empty = report("absent", Some("gb10"), false, &[]);
        assert!(render(&empty, Canvas::sized(80, false)).contains("No matching repositories"));
    }
}
