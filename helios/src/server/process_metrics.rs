/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Standard Prometheus process metrics (`process_*`) with zero external dependencies.

use std::fmt::Write;
#[cfg(target_os = "linux")]
use std::sync::OnceLock;

#[cfg(target_os = "linux")]
static PROCESS_START_TIME_SECONDS: OnceLock<f64> = OnceLock::new();

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct ProcessSnapshot {
    pub cpu_seconds_total: Option<f64>,
    pub resident_memory_bytes: Option<u64>,
    pub open_fds: Option<u64>,
    pub start_time_seconds: Option<f64>,
}

#[cfg(target_os = "linux")]
fn ticks_per_second() -> Option<f64> {
    // SAFETY: `sysconf(_SC_CLK_TCK)` is a thread-safe POSIX query returning ticks/sec or -1.
    let val = unsafe { libc::sysconf(libc::_SC_CLK_TCK) };
    (val > 0).then_some(val as f64)
}

#[cfg(target_os = "linux")]
fn page_size_bytes() -> Option<u64> {
    // SAFETY: `sysconf(_SC_PAGESIZE)` is a thread-safe POSIX query returning page size or -1.
    let val = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    (val > 0).then_some(val as u64)
}

/// Parses `(utime_ticks, stime_ticks, starttime_ticks, rss_pages)` from `/proc/self/stat`.
/// Locates the final `)` so process `comm` names containing spaces or parentheses parse cleanly.
#[cfg_attr(not(any(target_os = "linux", test)), allow(dead_code))]
fn parse_proc_stat(contents: &str) -> Option<(u64, u64, u64, u64)> {
    let end_comm = contents.rfind(')')?;
    let rest = contents.get(end_comm + 1..)?;
    let mut fields = rest.split_whitespace();
    // Fields after `)` begin at field 3 (`state`), so 0-based indices are:
    // 11 -> field 14 (utime), 12 -> field 15 (stime), 19 -> field 22 (starttime), 21 -> field 24 (rss).
    let utime: u64 = fields.nth(11)?.parse().ok()?;
    let stime: u64 = fields.next()?.parse().ok()?;
    let starttime: u64 = fields.nth(6)?.parse().ok()?;
    let rss_signed: i64 = fields.nth(1)?.parse().ok()?;
    let rss_pages = u64::try_from(rss_signed.max(0)).ok()?;
    Some((utime, stime, starttime, rss_pages))
}

#[cfg_attr(not(any(target_os = "linux", test)), allow(dead_code))]
fn parse_btime(contents: &str) -> Option<u64> {
    for line in contents.lines() {
        if let Some(rest) = line.strip_prefix("btime ") {
            return rest.trim().parse().ok();
        }
    }
    None
}

#[cfg(target_os = "linux")]
fn linux_start_time_seconds(starttime_ticks: u64, clk_tck: f64) -> Option<f64> {
    if let Some(&cached) = PROCESS_START_TIME_SECONDS.get() {
        return Some(cached);
    }
    let proc_stat = std::fs::read_to_string("/proc/stat").ok()?;
    let btime = parse_btime(&proc_stat)?;
    let computed = btime as f64 + (starttime_ticks as f64 / clk_tck);
    if !computed.is_finite() || computed <= 0.0 {
        return None;
    }
    let _ = PROCESS_START_TIME_SECONDS.set(computed);
    Some(computed)
}

#[cfg(target_os = "linux")]
pub(super) fn collect() -> ProcessSnapshot {
    let (cpu_seconds_total, resident_memory_bytes, start_time_seconds) =
        std::fs::read_to_string("/proc/self/stat")
            .ok()
            .and_then(|stat| parse_proc_stat(&stat))
            .map(|(utime, stime, starttime, rss_pages)| {
                let clk = ticks_per_second();
                let cpu = clk.map(|c| utime.saturating_add(stime) as f64 / c);
                let rss = page_size_bytes().map(|ps| rss_pages.saturating_mul(ps));
                let start = clk.and_then(|c| linux_start_time_seconds(starttime, c));
                (cpu, rss, start)
            })
            .unwrap_or((None, None, PROCESS_START_TIME_SECONDS.get().copied()));
    let open_fds = std::fs::read_dir("/proc/self/fd").ok().map(|entries| {
        // Subtract 1 for the directory descriptor opened by `read_dir` itself.
        (entries.count() as u64).saturating_sub(1)
    });
    ProcessSnapshot {
        cpu_seconds_total,
        resident_memory_bytes,
        open_fds,
        start_time_seconds,
    }
}

#[cfg(all(unix, not(target_os = "linux")))]
pub(super) fn collect() -> ProcessSnapshot {
    let cpu_seconds_total = {
        let mut usage: libc::rusage = unsafe { std::mem::zeroed() };
        // SAFETY: `usage` is a valid mutable `rusage` struct for `RUSAGE_SELF`.
        let rc = unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut usage) };
        if rc == 0 {
            let user = usage.ru_utime.tv_sec as f64 + usage.ru_utime.tv_usec as f64 / 1e6;
            let sys = usage.ru_stime.tv_sec as f64 + usage.ru_stime.tv_usec as f64 / 1e6;
            Some((user + sys).max(0.0))
        } else {
            None
        }
    };
    ProcessSnapshot {
        cpu_seconds_total,
        resident_memory_bytes: None,
        open_fds: None,
        start_time_seconds: None,
    }
}

#[cfg(not(unix))]
pub(super) fn collect() -> ProcessSnapshot {
    ProcessSnapshot {
        cpu_seconds_total: None,
        resident_memory_bytes: None,
        open_fds: None,
        start_time_seconds: None,
    }
}

pub(super) fn render(text: &mut String) {
    render_snapshot(text, collect());
}

fn render_snapshot(text: &mut String, snap: ProcessSnapshot) {
    if let Some(cpu) = snap.cpu_seconds_total {
        let _ = writeln!(
            text,
            "# HELP process_cpu_seconds_total Total user and system CPU time spent in seconds.\n# TYPE process_cpu_seconds_total counter\nprocess_cpu_seconds_total {cpu}"
        );
    }
    if let Some(rss) = snap.resident_memory_bytes {
        let _ = writeln!(
            text,
            "# HELP process_resident_memory_bytes Resident memory size in bytes.\n# TYPE process_resident_memory_bytes gauge\nprocess_resident_memory_bytes {rss}"
        );
    }
    if let Some(fds) = snap.open_fds {
        let _ = writeln!(
            text,
            "# HELP process_open_fds Number of open file descriptors.\n# TYPE process_open_fds gauge\nprocess_open_fds {fds}"
        );
    }
    if let Some(start) = snap.start_time_seconds {
        let _ = writeln!(
            text,
            "# HELP process_start_time_seconds Start time of the process since unix epoch in seconds.\n# TYPE process_start_time_seconds gauge\nprocess_start_time_seconds {start}"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_proc_stat_handles_spaces_and_parentheses_in_comm() {
        let line = "4242 (flare (worker) 1) S 1 42 42 0 -1 4194304 10 0 20 0 150 50 0 0 20 0 8 0 987654 104857600 4096 18446744073709551615\n";
        assert_eq!(parse_proc_stat(line), Some((150, 50, 987654, 4096)));

        let neg_rss = "4242 (flare) S 1 42 42 0 -1 4194304 10 0 20 0 15 5 0 0 20 0 8 0 100 0 -12 0\n";
        assert_eq!(parse_proc_stat(neg_rss), Some((15, 5, 100, 0)));

        assert_eq!(parse_proc_stat("4242 no_parens S 1 2 3"), None);
        assert_eq!(parse_proc_stat("4242 (short) S 1 2 3"), None);
    }

    #[test]
    fn parse_btime_extracts_boot_timestamp() {
        let stat = "cpu 1 2 3\nintr 0\nbtime 1700000000\nprocesses 100\n";
        assert_eq!(parse_btime(stat), Some(1_700_000_000));
        assert_eq!(parse_btime("cpu 1 2 3\n"), None);
    }

    #[test]
    fn render_snapshot_emits_available_and_omits_missing_process_metrics() {
        let mut full = String::new();
        render_snapshot(
            &mut full,
            ProcessSnapshot {
                cpu_seconds_total: Some(12.5),
                resident_memory_bytes: Some(67_108_864),
                open_fds: Some(42),
                start_time_seconds: Some(1_700_000_123.5),
            },
        );
        for line in [
            "# TYPE process_cpu_seconds_total counter",
            "process_cpu_seconds_total 12.5",
            "# TYPE process_resident_memory_bytes gauge",
            "process_resident_memory_bytes 67108864",
            "# TYPE process_open_fds gauge",
            "process_open_fds 42",
            "# TYPE process_start_time_seconds gauge",
            "process_start_time_seconds 1700000123.5",
        ] {
            assert!(full.lines().any(|l| l == line), "missing {line}");
        }

        let mut empty = String::new();
        render_snapshot(
            &mut empty,
            ProcessSnapshot {
                cpu_seconds_total: None,
                resident_memory_bytes: None,
                open_fds: None,
                start_time_seconds: None,
            },
        );
        assert!(empty.is_empty());
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn live_linux_process_metrics_are_populated_and_track_open_fds() {
        let snap = collect();
        assert!(snap.cpu_seconds_total.is_some_and(|v| v >= 0.0 && v.is_finite()));
        assert!(snap.resident_memory_bytes.is_some_and(|v| v > 0));
        assert!(snap.open_fds.is_some_and(|v| v > 0));
        assert!(
            snap.start_time_seconds
                .is_some_and(|v| v > 1_600_000_000.0 && v.is_finite())
        );

        // Opening 8 extra descriptors raises `open_fds` observably even if sibling test threads fluctuate slightly.
        let before = collect().open_fds.unwrap();
        let held: Vec<_> = (0..8)
            .map(|_| std::fs::File::open("/dev/null").unwrap())
            .collect();
        let during = collect().open_fds.unwrap();
        assert!(during >= before + 4, "before={before}, during={during}");
        drop(held);
    }
}
