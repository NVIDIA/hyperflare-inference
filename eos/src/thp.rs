/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Pure Linux transparent hugepage (THP) sysfs token parsing and policy classification.

use std::path::Path;

/// Parsed `/sys/kernel/mm/transparent_hugepage/enabled` mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ThpEnabled {
    Always,
    Madvise,
    Never,
    Unknown,
}

/// Parsed `/sys/kernel/mm/transparent_hugepage/defrag` mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ThpDefrag {
    Always,
    Defer,
    DeferPlusMadvise,
    Madvise,
    Never,
    Unknown,
}

/// Extract the active `[token]` from a Linux sysfs choice file.
pub fn parse_active_sysfs_token(contents: &str) -> Option<&str> {
    contents
        .split_whitespace()
        .find_map(|token| token.strip_prefix('[')?.strip_suffix(']'))
        .filter(|token| !token.is_empty())
}

/// Parse `/sys/kernel/mm/transparent_hugepage/enabled` into [`ThpEnabled`].
pub fn parse_thp_enabled(contents: &str) -> ThpEnabled {
    match parse_active_sysfs_token(contents) {
        Some("always") => ThpEnabled::Always,
        Some("madvise") => ThpEnabled::Madvise,
        Some("never") => ThpEnabled::Never,
        _ => ThpEnabled::Unknown,
    }
}

/// Parse `/sys/kernel/mm/transparent_hugepage/defrag` into [`ThpDefrag`].
pub fn parse_thp_defrag(contents: &str) -> ThpDefrag {
    match parse_active_sysfs_token(contents) {
        Some("always") => ThpDefrag::Always,
        Some("defer") => ThpDefrag::Defer,
        Some("defer+madvise") => ThpDefrag::DeferPlusMadvise,
        Some("madvise") => ThpDefrag::Madvise,
        Some("never") => ThpDefrag::Never,
        _ => ThpDefrag::Unknown,
    }
}

/// Reports whether Linux THP `defrag` is strictly non-blocking (`defer` or `never`).
pub fn thp_defrag_nonblocking(defrag: ThpDefrag) -> bool {
    matches!(defrag, ThpDefrag::Defer | ThpDefrag::Never)
}

/// Reports whether private anonymous mappings can safely receive non-blocking `MADV_HUGEPAGE`.
///
/// Requires a known `always` or `madvise` `enabled` mode (failing closed on `Unknown`) and a
/// non-blocking `defrag` mode (`defer` or `never`).
pub fn should_advise_hugepage_nonblocking(enabled: ThpEnabled, defrag: ThpDefrag) -> bool {
    matches!(enabled, ThpEnabled::Always | ThpEnabled::Madvise) && thp_defrag_nonblocking(defrag)
}

/// Reports whether Linux uses non-blocking opportunistic kernel-default THP when `MADV_HUGEPAGE`
/// is omitted (`enabled=always` with `defrag=madvise` or `defrag=defer+madvise`).
pub fn is_kernel_default_opportunistic(enabled: ThpEnabled, defrag: ThpDefrag) -> bool {
    enabled == ThpEnabled::Always
        && matches!(defrag, ThpDefrag::Madvise | ThpDefrag::DeferPlusMadvise)
}

/// Validate a reported `hpage_pmd_size` against `base_page_size`.
pub fn validate_hpage_pmd_size(hpage_pmd_size: usize, base_page_size: usize) -> Option<usize> {
    if base_page_size.is_power_of_two()
        && hpage_pmd_size.is_power_of_two()
        && hpage_pmd_size > base_page_size
    {
        Some(hpage_pmd_size)
    } else {
        None
    }
}

/// Derive the default Linux PMD hugepage size from `base_page_size` when `hpage_pmd_size` is
/// unreadable: 2 MiB on 4 KiB kernels, 32 MiB on 16 KiB kernels, and 512 MiB on 64 KiB kernels.
pub fn default_hpage_pmd_size(base_page_size: usize) -> Option<usize> {
    if !base_page_size.is_power_of_two() || base_page_size < 8 {
        return None;
    }
    let derived = (base_page_size / 8).checked_mul(base_page_size)?;
    validate_hpage_pmd_size(derived, base_page_size)
}

/// Parse and validate `hpage_pmd_size` file contents against `base_page_size`.
pub fn parse_hpage_pmd_size(contents: &str, base_page_size: usize) -> Option<usize> {
    let parsed = contents.trim().parse::<usize>().ok()?;
    validate_hpage_pmd_size(parsed, base_page_size)
}

/// Read and validate `hpage_pmd_size` under `thp_dir`, falling back to
/// [`default_hpage_pmd_size`] when the sysfs file is absent or unreadable.
///
/// Returns `None` when `hpage_pmd_size` exists and contains an invalid value or when
/// `base_page_size` itself is invalid.
pub fn read_hpage_pmd_size_under(thp_dir: &Path, base_page_size: usize) -> Option<usize> {
    match std::fs::read_to_string(thp_dir.join("hpage_pmd_size")) {
        Ok(contents) => parse_hpage_pmd_size(&contents, base_page_size),
        Err(_) => default_hpage_pmd_size(base_page_size),
    }
}
