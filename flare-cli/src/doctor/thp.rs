/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Linux transparent hugepage (THP / mTHP) host preflight check for mapped-host serving.

use std::{fs, path::Path};

use super::{Check, CheckStatus};

const TWO_MIB: u64 = 2 * 1024 * 1024;
const DEFAULT_ARM64_64K_PMD_BYTES: u64 = 512 * 1024 * 1024;

fn large_pmd_remediation(pmd_kb: u64) -> String {
    format!(
        "Configure non-blocking 2 MiB mTHP in /etc/tmpfiles.d/flare-thp.conf:\n  \
         w /sys/kernel/mm/transparent_hugepage/enabled - - - - madvise\n  \
         w /sys/kernel/mm/transparent_hugepage/defrag - - - - never\n  \
         w /sys/kernel/mm/transparent_hugepage/hugepages-{pmd_kb}kB/enabled - - - - never\n  \
         w /sys/kernel/mm/transparent_hugepage/hugepages-2048kB/enabled - - - - inherit\n\
         Then apply with `sudo systemd-tmpfiles --create /etc/tmpfiles.d/flare-thp.conf`."
    )
}

const STANDARD_PMD_REMEDIATION: &str = "Configure non-blocking THP in /etc/tmpfiles.d/flare-thp.conf:\n  \
w /sys/kernel/mm/transparent_hugepage/enabled - - - - madvise\n  \
w /sys/kernel/mm/transparent_hugepage/defrag - - - - never\n\
Then apply with `sudo systemd-tmpfiles --create /etc/tmpfiles.d/flare-thp.conf`.";

/// Parse the active `[token]` from a Linux sysfs THP choice file.
fn parse_selected(contents: &str) -> Option<&str> {
    let start = contents.find('[')? + 1;
    let end = start + contents[start..].find(']')?;
    let token = contents[start..end].trim();
    (!token.is_empty()).then_some(token)
}

fn read_selected(path: &Path) -> Option<String> {
    let text = fs::read_to_string(path).ok()?;
    parse_selected(&text).map(str::to_owned)
}

fn read_pmd_bytes(thp_dir: &Path) -> u64 {
    if let Ok(text) = fs::read_to_string(thp_dir.join("hpage_pmd_size"))
        && let Ok(bytes) = text.trim().parse::<u64>()
        && bytes > 0
    {
        return bytes;
    }
    if thp_dir.join("hugepages-524288kB/enabled").exists() {
        return DEFAULT_ARM64_64K_PMD_BYTES;
    }
    TWO_MIB
}

fn mthp_active_for_madvise(mode: &str) -> bool {
    matches!(mode, "always" | "inherit" | "madvise")
}

/// Inspect Linux `/sys/kernel/mm/transparent_hugepage` settings for mapped-host hugepage coverage.
///
/// Returns `None` when the sysfs THP directory is absent.
pub(super) fn check_host(sysfs: &Path) -> Option<Check> {
    let thp_dir = sysfs.join("kernel/mm/transparent_hugepage");
    if !thp_dir.is_dir() {
        return None;
    }

    let enabled = read_selected(&thp_dir.join("enabled"));
    let defrag = read_selected(&thp_dir.join("defrag"));
    let (Some(enabled), Some(defrag)) = (enabled, defrag) else {
        return Some(Check {
            id: "host.thp".into(),
            name: "Transparent hugepages".into(),
            status: CheckStatus::Unverified,
            expected: Some("enabled=madvise, defrag=never".into()),
            actual: Some("unreadable".into()),
            detail: "Could not read /sys/kernel/mm/transparent_hugepage/{enabled,defrag}.".into(),
            remediation: Some("Verify read access to /sys/kernel/mm/transparent_hugepage.".into()),
        });
    };

    let pmd_bytes = read_pmd_bytes(&thp_dir);
    let pmd_kb = pmd_bytes / 1024;
    let pmd_mib = pmd_bytes / (1024 * 1024);
    let large_pmd = pmd_bytes > TWO_MIB;
    let mthp_2m = read_selected(&thp_dir.join("hugepages-2048kB/enabled"));
    let mthp_pmd = large_pmd
        .then(|| read_selected(&thp_dir.join(format!("hugepages-{pmd_kb}kB/enabled"))))
        .flatten();

    let expected = if large_pmd {
        "enabled=madvise (or always), defrag=never, hugepages-2048kB=inherit".to_owned()
    } else {
        "enabled=madvise (or always), defrag=never (or defer)".to_owned()
    };
    let actual = match (&mthp_2m, &mthp_pmd) {
        (Some(m2), Some(mp)) if large_pmd => {
            format!("enabled={enabled}, defrag={defrag}, 2M={m2}, {pmd_mib}M={mp}")
        }
        (Some(m2), None) if large_pmd => {
            format!("enabled={enabled}, defrag={defrag}, 2M={m2}")
        }
        _ => format!("enabled={enabled}, defrag={defrag}"),
    };
    let remediation = if large_pmd {
        large_pmd_remediation(pmd_kb)
    } else {
        STANDARD_PMD_REMEDIATION.to_owned()
    };

    let make = |status: CheckStatus, detail: String, rem: Option<&str>| Check {
        id: "host.thp".into(),
        name: "Transparent hugepages".into(),
        status,
        expected: Some(expected.clone()),
        actual: Some(actual.clone()),
        detail,
        remediation: rem.map(str::to_owned),
    };

    if enabled == "never" {
        return Some(make(
            CheckStatus::Warn,
            "THP is disabled (enabled=never); MappedHost allocations remain on base pages.".into(),
            Some(&remediation),
        ));
    }

    if !matches!(defrag.as_str(), "never" | "defer") {
        let detail = if large_pmd {
            format!(
                "THP defrag is {defrag} (enabled={enabled}); synchronous compaction disables \
                 parallel non-blocking MappedHost pre-faulting, and fragmented regions fall \
                 back to base pages instead of {pmd_mib} MiB PMD hugepages."
            )
        } else {
            format!(
                "THP defrag is {defrag} (enabled={enabled}); synchronous compaction disables \
                 parallel non-blocking MappedHost pre-faulting."
            )
        };
        return Some(make(CheckStatus::Warn, detail, Some(&remediation)));
    }

    if large_pmd && defrag == "defer" {
        return Some(make(
            CheckStatus::Warn,
            format!(
                "THP defrag is defer on a {pmd_mib} MiB PMD host; failed hugepage faults \
                 wake kcompactd to migrate pages during serving, causing tail-latency spikes."
            ),
            Some(&remediation),
        ));
    }

    if large_pmd {
        match mthp_2m.as_deref() {
            Some(mode) if !mthp_active_for_madvise(mode) => {
                return Some(make(
                    CheckStatus::Warn,
                    format!(
                        "2 MiB mTHP (hugepages-2048kB) is {mode} on a {pmd_mib} MiB PMD host; \
                         fragmented memory falls back to base pages instead of 2 MiB hugepages."
                    ),
                    Some(&remediation),
                ));
            }
            Some(mode) => {
                let pmd_note = mthp_pmd
                    .as_deref()
                    .map(|p| format!(", {pmd_mib} MiB PMD={p}"))
                    .unwrap_or_default();
                return Some(make(
                    CheckStatus::Pass,
                    format!(
                        "Non-blocking 2 MiB mTHP active (enabled={enabled}, defrag={defrag}, \
                         2 MiB={mode}{pmd_note})."
                    ),
                    None,
                ));
            }
            None => {
                return Some(make(
                    CheckStatus::Pass,
                    format!(
                        "Non-blocking THP active (enabled={enabled}, defrag={defrag}, \
                         {pmd_mib} MiB PMD; per-size mTHP sysfs absent)."
                    ),
                    None,
                ));
            }
        }
    }

    Some(make(
        CheckStatus::Pass,
        format!("Non-blocking THP active (enabled={enabled}, defrag={defrag}, {pmd_mib} MiB PMD)."),
        None,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn write_thp(
        root: &Path,
        enabled: &str,
        defrag: &str,
        pmd_bytes: Option<u64>,
        mthp: &[(&str, &str)],
    ) {
        let dir = root.join("kernel/mm/transparent_hugepage");
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("enabled"), enabled).unwrap();
        fs::write(dir.join("defrag"), defrag).unwrap();
        if let Some(bytes) = pmd_bytes {
            fs::write(dir.join("hpage_pmd_size"), format!("{bytes}\n")).unwrap();
        }
        for (size, value) in mthp {
            let sub = dir.join(format!("hugepages-{size}"));
            fs::create_dir_all(&sub).unwrap();
            fs::write(sub.join("enabled"), value).unwrap();
        }
    }

    #[test]
    fn absent_sysfs_returns_none() {
        let dir = tempfile::tempdir().unwrap();
        assert!(check_host(dir.path()).is_none());
    }

    #[test]
    fn ubuntu_arm64_default_warns_on_blocking_defrag() {
        let dir = tempfile::tempdir().unwrap();
        write_thp(
            dir.path(),
            "always [madvise] never\n",
            "always defer defer+madvise [madvise] never\n",
            Some(512 * 1024 * 1024),
            &[
                ("2048kB", "always inherit madvise [never]\n"),
                ("524288kB", "always [inherit] madvise never\n"),
            ],
        );
        let check = check_host(dir.path()).unwrap();
        assert_eq!(check.id, "host.thp");
        assert_eq!(check.status, CheckStatus::Warn);
        assert!(check.detail.contains("512 MiB PMD"));
        assert!(
            check
                .remediation
                .as_deref()
                .unwrap()
                .contains("hugepages-2048kB/enabled")
        );
        assert!(
            check
                .remediation
                .as_deref()
                .unwrap()
                .contains("hugepages-524288kB/enabled")
        );
    }

    #[test]
    fn large_pmd_defer_warns_on_kcompactd_stalls() {
        let dir = tempfile::tempdir().unwrap();
        write_thp(
            dir.path(),
            "always [madvise] never\n",
            "always [defer] defer+madvise madvise never\n",
            Some(512 * 1024 * 1024),
            &[
                ("2048kB", "always [inherit] madvise never\n"),
                ("524288kB", "always [inherit] madvise never\n"),
            ],
        );
        let check = check_host(dir.path()).unwrap();
        assert_eq!(check.status, CheckStatus::Warn);
        assert!(check.detail.contains("kcompactd"));
    }

    #[test]
    fn large_pmd_defrag_never_without_2m_mthp_warns() {
        let dir = tempfile::tempdir().unwrap();
        write_thp(
            dir.path(),
            "always [madvise] never\n",
            "always defer defer+madvise madvise [never]\n",
            Some(512 * 1024 * 1024),
            &[
                ("2048kB", "always inherit madvise [never]\n"),
                ("524288kB", "always [inherit] madvise never\n"),
            ],
        );
        let check = check_host(dir.path()).unwrap();
        assert_eq!(check.status, CheckStatus::Warn);
        assert!(check.detail.contains("hugepages-2048kB"));
    }

    #[test]
    fn large_pmd_defrag_never_with_2m_mthp_passes() {
        let dir = tempfile::tempdir().unwrap();
        write_thp(
            dir.path(),
            "always [madvise] never\n",
            "always defer defer+madvise madvise [never]\n",
            Some(512 * 1024 * 1024),
            &[
                ("2048kB", "always [inherit] madvise never\n"),
                ("524288kB", "always inherit madvise [never]\n"),
            ],
        );
        let check = check_host(dir.path()).unwrap();
        assert_eq!(check.status, CheckStatus::Pass);
        assert!(check.remediation.is_none());
        assert!(check.detail.contains("2 MiB=inherit"));
    }

    #[test]
    fn standard_2m_pmd_nonblocking_passes_and_disabled_warns() {
        let dir = tempfile::tempdir().unwrap();
        write_thp(
            dir.path(),
            "always [madvise] never\n",
            "always [defer] defer+madvise madvise never\n",
            Some(2 * 1024 * 1024),
            &[],
        );
        let pass = check_host(dir.path()).unwrap();
        assert_eq!(pass.status, CheckStatus::Pass);

        write_thp(
            dir.path(),
            "always madvise [never]\n",
            "always defer defer+madvise madvise [never]\n",
            Some(2 * 1024 * 1024),
            &[],
        );
        let warn = check_host(dir.path()).unwrap();
        assert_eq!(warn.status, CheckStatus::Warn);
        assert!(warn.detail.contains("enabled=never"));
    }
}
