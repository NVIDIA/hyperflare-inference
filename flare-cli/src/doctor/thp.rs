/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Linux transparent hugepage (THP / mTHP) host preflight check for mapped-host serving.

use std::{fmt::Write as _, fs, path::Path};

use flare_helios::thp::{
    ThpDefrag, ThpEnabled, is_kernel_default_opportunistic, parse_active_sysfs_token,
    parse_thp_defrag, parse_thp_enabled, read_hpage_pmd_size_under,
    should_advise_hugepage_nonblocking,
};

use super::{Check, CheckStatus};

const TWO_MIB: usize = 2 * 1024 * 1024;

const LARGE_PMD_MTHP_REMEDIATION: &str = "Configure non-blocking 2 MiB mTHP in \
/etc/tmpfiles.d/flare-thp.conf (applies host-wide):\n  \
w /sys/kernel/mm/transparent_hugepage/enabled - - - - madvise\n  \
w /sys/kernel/mm/transparent_hugepage/defrag - - - - never\n  \
w /sys/kernel/mm/transparent_hugepage/hugepages-2048kB/enabled - - - - inherit\n\
Then apply with `sudo systemd-tmpfiles --create /etc/tmpfiles.d/flare-thp.conf`.";

const STANDARD_PMD_REMEDIATION: &str = "Configure non-blocking THP in \
/etc/tmpfiles.d/flare-thp.conf (applies host-wide):\n  \
w /sys/kernel/mm/transparent_hugepage/enabled - - - - madvise\n  \
w /sys/kernel/mm/transparent_hugepage/defrag - - - - never\n\
Then apply with `sudo systemd-tmpfiles --create /etc/tmpfiles.d/flare-thp.conf`.";

fn read_selected(path: &Path) -> Option<String> {
    let text = fs::read_to_string(path).ok()?;
    parse_active_sysfs_token(&text).map(str::to_owned)
}

fn mthp_active(mode: &str, advises_madvise: bool) -> bool {
    if advises_madvise {
        matches!(mode, "always" | "inherit" | "madvise")
    } else {
        matches!(mode, "always" | "inherit")
    }
}

/// Inspect Linux `/sys/kernel/mm/transparent_hugepage` settings for mapped-host hugepage coverage.
///
/// Returns `None` when the sysfs THP directory is absent.
pub(super) fn check_host(sysfs: &Path) -> Option<Check> {
    check_host_with_page_size(sysfs, flare_helios::page_size())
}

fn check_host_with_page_size(sysfs: &Path, base_page_size: usize) -> Option<Check> {
    let thp_dir = sysfs.join("kernel/mm/transparent_hugepage");
    if !thp_dir.is_dir() {
        return None;
    }

    let enabled_text = fs::read_to_string(thp_dir.join("enabled")).ok();
    let defrag_text = fs::read_to_string(thp_dir.join("defrag")).ok();
    let (Some(enabled_text), Some(defrag_text)) = (enabled_text, defrag_text) else {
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

    let (Some(enabled), Some(defrag)) = (
        parse_active_sysfs_token(&enabled_text),
        parse_active_sysfs_token(&defrag_text),
    ) else {
        return Some(Check {
            id: "host.thp".into(),
            name: "Transparent hugepages".into(),
            status: CheckStatus::Unverified,
            expected: Some("enabled=madvise, defrag=never".into()),
            actual: Some("unreadable".into()),
            detail: "Could not parse active token from /sys/kernel/mm/transparent_hugepage/{enabled,defrag}."
                .into(),
            remediation: Some("Verify /sys/kernel/mm/transparent_hugepage/{enabled,defrag} format.".into()),
        });
    };

    let enabled_mode = parse_thp_enabled(&enabled_text);
    let defrag_mode = parse_thp_defrag(&defrag_text);

    let Some(pmd_bytes) = read_hpage_pmd_size_under(&thp_dir, base_page_size) else {
        let raw_pmd = fs::read_to_string(thp_dir.join("hpage_pmd_size"))
            .ok()
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "invalid".to_owned());
        return Some(Check {
            id: "host.thp".into(),
            name: "Transparent hugepages".into(),
            status: CheckStatus::Unverified,
            expected: Some(format!(
                "power-of-two hpage_pmd_size > {base_page_size} bytes"
            )),
            actual: Some(format!(
                "enabled={enabled}, defrag={defrag}, hpage_pmd_size={raw_pmd}"
            )),
            detail: format!(
                "Invalid /sys/kernel/mm/transparent_hugepage/hpage_pmd_size ({raw_pmd} for \
                 {base_page_size}-byte base pages); Flare falls back to base pages."
            ),
            remediation: Some(
                "Verify /sys/kernel/mm/transparent_hugepage/hpage_pmd_size reports a power-of-two \
                 size larger than the base page size."
                    .into(),
            ),
        });
    };

    let pmd_kb = pmd_bytes / 1024;
    let pmd_mib = pmd_bytes / (1024 * 1024);
    let large_pmd = pmd_bytes > TWO_MIB;
    let mthp_2m = large_pmd
        .then(|| read_selected(&thp_dir.join("hugepages-2048kB/enabled")))
        .flatten();
    let mthp_pmd = large_pmd
        .then(|| read_selected(&thp_dir.join(format!("hugepages-{pmd_kb}kB/enabled"))))
        .flatten();

    let expected = if large_pmd {
        if mthp_2m.is_some() {
            "enabled=madvise|always with defrag=never (2M=always|inherit|madvise), or \
             enabled=always with defrag=madvise (2M=always|inherit)"
        } else {
            "enabled=madvise|always with defrag=never, or enabled=always with defrag=madvise"
        }
    } else {
        "enabled=madvise with defrag=never|defer, or enabled=always with \
         defrag=never|defer|madvise|defer+madvise"
    };

    let mut actual = format!("enabled={enabled}, defrag={defrag}");
    if let Some(m2) = &mthp_2m {
        let _ = write!(actual, ", 2M={m2}");
    }
    if let Some(mp) = &mthp_pmd {
        let _ = write!(actual, ", {pmd_mib}M={mp}");
    }

    let warn_remediation = || -> &'static str {
        if large_pmd && mthp_2m.is_some() {
            LARGE_PMD_MTHP_REMEDIATION
        } else {
            STANDARD_PMD_REMEDIATION
        }
    };

    let make = |status: CheckStatus, detail: String, rem: Option<&str>| Check {
        id: "host.thp".into(),
        name: "Transparent hugepages".into(),
        status,
        expected: Some(expected.to_owned()),
        actual: Some(actual.clone()),
        detail,
        remediation: rem.map(str::to_owned),
    };

    match enabled_mode {
        ThpEnabled::Never => {
            return Some(make(
                CheckStatus::Warn,
                "THP is disabled (enabled=never); MappedHost allocations remain on base pages."
                    .into(),
                Some(warn_remediation()),
            ));
        }
        ThpEnabled::Unknown => {
            return Some(make(
                CheckStatus::Warn,
                format!(
                    "Unrecognized THP enabled mode '{enabled}' (defrag={defrag}); Flare disables \
                     non-blocking MADV_HUGEPAGE and parallel MappedHost pre-faulting."
                ),
                Some(warn_remediation()),
            ));
        }
        ThpEnabled::Always | ThpEnabled::Madvise => {}
    }

    let advises_madvise = should_advise_hugepage_nonblocking(enabled_mode, defrag_mode);
    let opportunistic = is_kernel_default_opportunistic(enabled_mode, defrag_mode);
    if !advises_madvise && !opportunistic {
        let detail = if defrag_mode == ThpDefrag::Unknown {
            format!(
                "Unrecognized THP defrag mode '{defrag}' (enabled={enabled}); Flare disables \
                 non-blocking MADV_HUGEPAGE and parallel MappedHost pre-faulting."
            )
        } else if large_pmd {
            format!(
                "THP defrag is {defrag} (enabled={enabled}); synchronous compaction prevents \
                 parallel non-blocking MappedHost pre-faulting, and fragmented regions cannot \
                 claim {pmd_mib} MiB PMD hugepages."
            )
        } else {
            format!(
                "THP defrag is {defrag} (enabled={enabled}); synchronous compaction prevents \
                 parallel non-blocking MappedHost pre-faulting."
            )
        };
        return Some(make(CheckStatus::Warn, detail, Some(warn_remediation())));
    }

    if large_pmd && matches!(defrag_mode, ThpDefrag::Defer | ThpDefrag::DeferPlusMadvise) {
        return Some(make(
            CheckStatus::Warn,
            format!(
                "THP defrag is {defrag} on a {pmd_mib} MiB PMD host; failed hugepage faults \
                 wake kcompactd to migrate pages during serving, causing tail-latency spikes."
            ),
            Some(warn_remediation()),
        ));
    }

    if large_pmd
        && let Some(mode) = mthp_2m.as_deref()
        && !mthp_active(mode, advises_madvise)
    {
        let detail = if opportunistic && mode == "madvise" {
            format!(
                "2 MiB mTHP (hugepages-2048kB) is madvise under enabled=always, defrag=madvise \
                 on a {pmd_mib} MiB PMD host; Flare omits MADV_HUGEPAGE to avoid synchronous \
                 compaction, so 2 MiB mTHP requires always or inherit."
            )
        } else {
            format!(
                "2 MiB mTHP (hugepages-2048kB) is {mode} on a {pmd_mib} MiB PMD host; \
                 fragmented memory falls back to base pages instead of 2 MiB hugepages."
            )
        };
        return Some(make(CheckStatus::Warn, detail, Some(warn_remediation())));
    }

    let label = if large_pmd && mthp_2m.is_some() {
        "Non-blocking 2 MiB mTHP active"
    } else {
        "Non-blocking THP active"
    };
    let mut detail = format!("{label} (enabled={enabled}, defrag={defrag}");
    if large_pmd {
        if let Some(mode) = mthp_2m.as_deref() {
            let _ = write!(detail, ", 2 MiB={mode}");
            if let Some(pmd_mode) = mthp_pmd.as_deref() {
                let _ = write!(detail, ", {pmd_mib} MiB PMD={pmd_mode}");
            }
        } else {
            let _ = write!(detail, ", {pmd_mib} MiB PMD; per-size mTHP sysfs absent");
        }
    } else {
        let _ = write!(detail, ", {pmd_mib} MiB PMD");
    }
    detail.push_str(").");

    Some(make(CheckStatus::Pass, detail, None))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        doctor::{Interconnect, Report, render},
        inspect::Canvas,
    };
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

    fn strip_ansi(text: &str) -> String {
        let mut out = String::with_capacity(text.len());
        let mut chars = text.chars().peekable();
        while let Some(c) = chars.next() {
            if c == '\x1b' && chars.peek() == Some(&'[') {
                chars.next();
                for next in chars.by_ref() {
                    if next.is_ascii_alphabetic() {
                        break;
                    }
                }
            } else {
                out.push(c);
            }
        }
        out
    }

    #[test]
    fn absent_sysfs_returns_none() {
        let dir = tempfile::tempdir().unwrap();
        assert!(check_host_with_page_size(dir.path(), 4096).is_none());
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
        let check = check_host_with_page_size(dir.path(), 65536).unwrap();
        assert_eq!(check.id, "host.thp");
        assert_eq!(check.status, CheckStatus::Warn);
        assert!(check.detail.contains("512 MiB PMD"));
        let rem = check.remediation.as_deref().unwrap();
        assert!(rem.contains("applies host-wide"));
        assert!(rem.contains("hugepages-2048kB/enabled"));
        assert!(!rem.contains("hugepages-524288kB/enabled"));
    }

    #[test]
    fn large_pmd_without_mthp_sysfs_uses_standard_remediation() {
        let dir = tempfile::tempdir().unwrap();
        write_thp(
            dir.path(),
            "always [madvise] never\n",
            "always defer defer+madvise [madvise] never\n",
            Some(512 * 1024 * 1024),
            &[],
        );
        let check = check_host_with_page_size(dir.path(), 65536).unwrap();
        assert_eq!(check.status, CheckStatus::Warn);
        let rem = check.remediation.as_deref().unwrap();
        assert!(rem.contains("applies host-wide"));
        assert!(rem.contains("/sys/kernel/mm/transparent_hugepage/enabled"));
        assert!(rem.contains("/sys/kernel/mm/transparent_hugepage/defrag"));
        assert!(!rem.contains("hugepages-2048kB"));
        assert!(!rem.contains("hugepages-524288kB"));
    }

    #[test]
    fn large_pmd_defer_and_always_defer_plus_madvise_warn_on_kcompactd() {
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
        let defer = check_host_with_page_size(dir.path(), 65536).unwrap();
        assert_eq!(defer.status, CheckStatus::Warn);
        assert!(defer.detail.contains("kcompactd"));

        write_thp(
            dir.path(),
            "[always] madvise never\n",
            "always defer [defer+madvise] madvise never\n",
            Some(512 * 1024 * 1024),
            &[
                ("2048kB", "always [inherit] madvise never\n"),
                ("524288kB", "always [inherit] madvise never\n"),
            ],
        );
        let defer_madvise = check_host_with_page_size(dir.path(), 65536).unwrap();
        assert_eq!(defer_madvise.status, CheckStatus::Warn);
        assert!(defer_madvise.detail.contains("kcompactd"));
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
        let check = check_host_with_page_size(dir.path(), 65536).unwrap();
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
        let check = check_host_with_page_size(dir.path(), 65536).unwrap();
        assert_eq!(check.status, CheckStatus::Pass);
        assert!(check.remediation.is_none());
        assert!(check.detail.contains("2 MiB=inherit"));
        assert!(check.expected.as_deref().unwrap().contains("2M=always|inherit|madvise"));
    }

    #[test]
    fn kernel_default_opportunistic_matches_eos_policy() {
        let dir = tempfile::tempdir().unwrap();
        // Standard 2 MiB PMD: (always, madvise) and (always, defer+madvise) both pass.
        for defrag in [
            "always defer defer+madvise [madvise] never\n",
            "always defer [defer+madvise] madvise never\n",
        ] {
            write_thp(
                dir.path(),
                "[always] madvise never\n",
                defrag,
                Some(2 * 1024 * 1024),
                &[],
            );
            let check = check_host_with_page_size(dir.path(), 4096).unwrap();
            assert_eq!(check.status, CheckStatus::Pass, "failed for defrag={defrag}");
            assert!(check.remediation.is_none());
        }

        // Large PMD with (always, madvise): passes with 2M=inherit, warns with 2M=madvise because
        // Flare intentionally omits MADV_HUGEPAGE under KernelDefaultOpportunistic.
        let large_dir = tempfile::tempdir().unwrap();
        write_thp(
            large_dir.path(),
            "[always] madvise never\n",
            "always defer defer+madvise [madvise] never\n",
            Some(512 * 1024 * 1024),
            &[("2048kB", "always [inherit] madvise never\n")],
        );
        let pass = check_host_with_page_size(large_dir.path(), 65536).unwrap();
        assert_eq!(pass.status, CheckStatus::Pass);

        write_thp(
            large_dir.path(),
            "[always] madvise never\n",
            "always defer defer+madvise [madvise] never\n",
            Some(512 * 1024 * 1024),
            &[("2048kB", "always inherit [madvise] never\n")],
        );
        let warn = check_host_with_page_size(large_dir.path(), 65536).unwrap();
        assert_eq!(warn.status, CheckStatus::Warn);
        assert!(warn.detail.contains("omits MADV_HUGEPAGE"));
    }

    #[test]
    fn unrecognized_enabled_and_defrag_tokens_fail_closed() {
        let dir = tempfile::tempdir().unwrap();
        write_thp(
            dir.path(),
            "always madvise never [custom]\n",
            "always defer defer+madvise madvise [never]\n",
            Some(2 * 1024 * 1024),
            &[],
        );
        let bad_enabled = check_host_with_page_size(dir.path(), 4096).unwrap();
        assert_eq!(bad_enabled.status, CheckStatus::Warn);
        assert!(bad_enabled.detail.contains("Unrecognized THP enabled mode"));

        write_thp(
            dir.path(),
            "always [madvise] never\n",
            "always defer [custom] madvise never\n",
            Some(2 * 1024 * 1024),
            &[],
        );
        let bad_defrag = check_host_with_page_size(dir.path(), 4096).unwrap();
        assert_eq!(bad_defrag.status, CheckStatus::Warn);
        assert!(bad_defrag.detail.contains("Unrecognized THP defrag mode"));
    }

    #[test]
    fn missing_hpage_pmd_size_derives_32m_for_16k_base_pages() {
        let dir = tempfile::tempdir().unwrap();
        write_thp(
            dir.path(),
            "always [madvise] never\n",
            "always defer defer+madvise madvise [never]\n",
            None,
            &[("2048kB", "always inherit madvise [never]\n")],
        );
        let check = check_host_with_page_size(dir.path(), 16384).unwrap();
        assert_eq!(check.status, CheckStatus::Warn);
        assert!(check.detail.contains("32 MiB PMD"));
        assert!(check.detail.contains("hugepages-2048kB"));
    }

    #[test]
    fn invalid_hpage_pmd_size_returns_unverified() {
        for (raw, base_page) in [("65536", 65536), ("0", 4096), ("3145728", 4096), ("bogus", 4096)] {
            let dir = tempfile::tempdir().unwrap();
            write_thp(
                dir.path(),
                "always [madvise] never\n",
                "always defer defer+madvise madvise [never]\n",
                None,
                &[],
            );
            fs::write(
                dir.path().join("kernel/mm/transparent_hugepage/hpage_pmd_size"),
                format!("{raw}\n"),
            )
            .unwrap();
            let check = check_host_with_page_size(dir.path(), base_page).unwrap();
            assert_eq!(
                check.status,
                CheckStatus::Unverified,
                "expected Unverified for raw={raw}, base_page={base_page}"
            );
            assert!(check.detail.contains("Invalid"));
            assert!(!check.detail.contains("0 MiB PMD"));
        }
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
        let pass = check_host_with_page_size(dir.path(), 4096).unwrap();
        assert_eq!(pass.status, CheckStatus::Pass);

        write_thp(
            dir.path(),
            "always madvise [never]\n",
            "always defer defer+madvise madvise [never]\n",
            Some(2 * 1024 * 1024),
            &[],
        );
        let warn = check_host_with_page_size(dir.path(), 4096).unwrap();
        assert_eq!(warn.status, CheckStatus::Warn);
        assert!(warn.detail.contains("enabled=never"));
    }

    #[test]
    fn render_preserves_multiline_remediation_lines_and_framing() {
        let dir_std = tempfile::tempdir().unwrap();
        write_thp(
            dir_std.path(),
            "always [madvise] never\n",
            "always defer defer+madvise [madvise] never\n",
            Some(2 * 1024 * 1024),
            &[],
        );
        let std_check = check_host_with_page_size(dir_std.path(), 4096).unwrap();

        let dir_large = tempfile::tempdir().unwrap();
        write_thp(
            dir_large.path(),
            "always [madvise] never\n",
            "always defer defer+madvise [madvise] never\n",
            Some(512 * 1024 * 1024),
            &[("2048kB", "always inherit madvise [never]\n")],
        );
        let large_check = check_host_with_page_size(dir_large.path(), 65536).unwrap();

        for (is_large, check) in [(false, std_check), (true, large_check)] {
            let report = Report {
                platform: "linux",
                interconnect: Interconnect::SingleGpu,
                pcie_tp_checks_required: false,
                gpus: vec![],
                bridges: vec![],
                notes: vec![],
                checks: vec![check],
                ok: false,
                all_verified: false,
            }
            .finalize();

            for width in [80usize, 120usize] {
                for color in [false, true] {
                    let rendered = render(&report, Canvas::sized(width, color));
                    let plain = strip_ansi(&rendered);

                    // Every panel border and content row must have exact visible width.
                    for line in plain.lines().filter(|l| !l.is_empty()) {
                        assert_eq!(
                            line.chars().count(),
                            width,
                            "panel width mismatch (large={is_large}, width={width}, color={color}): {line:?}"
                        );
                    }

                    // Standard tmpfiles.d directives stay completely intact at both 80 and 120.
                    assert!(
                        plain.contains(
                            "│     w /sys/kernel/mm/transparent_hugepage/enabled - - - - madvise"
                        ),
                        "enabled directive mangled (large={is_large}, width={width}, color={color}):\n{plain}"
                    );
                    assert!(
                        plain.contains(
                            "│     w /sys/kernel/mm/transparent_hugepage/defrag - - - - never"
                        ),
                        "defrag directive mangled (large={is_large}, width={width}, color={color}):\n{plain}"
                    );
                    // No trailing line loses its 2-space note margin.
                    assert!(
                        plain.contains("│   Then apply with"),
                        "missing indented follow-up line (large={is_large}, width={width}, color={color}):\n{plain}"
                    );
                    if is_large {
                        if width >= 120 {
                            assert!(
                                plain.contains(
                                    "│     w /sys/kernel/mm/transparent_hugepage/hugepages-2048kB/enabled - - - - inherit"
                                ),
                                "2 MiB mTHP directive mangled at width 120:\n{plain}"
                            );
                        } else {
                            assert!(
                                plain.contains(
                                    "│     w /sys/kernel/mm/transparent_hugepage/hugepages-2048kB/enabled"
                                ),
                                "2 MiB mTHP path broken at width 80:\n{plain}"
                            );
                        }
                    }

                    // In color mode, every remediation line must open and close its own dim style
                    // without leaking stray resets across lines.
                    if color {
                        for line in rendered.lines().filter(|l| l.contains("transparent_hugepage")) {
                            let opens = line.matches("\x1b[2m").count();
                            let closes = line.matches("\x1b[0m").count();
                            assert!(
                                opens >= 1 && closes >= opens,
                                "broken ANSI dim styling on line: {line:?}"
                            );
                        }
                    }
                }
            }
        }
    }
}
