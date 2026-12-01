/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use std::{
    fs::{File, OpenOptions},
    io,
    os::{fd::AsRawFd, unix::fs::OpenOptionsExt},
    path::Path,
};

/// # Safety
///
/// `address` must be valid for writes of `bytes` bytes for the call.
pub unsafe fn read_at_raw(
    file: &File,
    address: *mut u8,
    bytes: usize,
    offset: u64,
) -> io::Result<usize> {
    let offset = libc::off_t::try_from(offset).map_err(|_| io::ErrorKind::InvalidInput)?;
    loop {
        let count = unsafe { libc::pread(file.as_raw_fd(), address.cast(), bytes, offset) };
        if count >= 0 {
            return Ok(count as usize);
        }
        let error = io::Error::last_os_error();
        if error.kind() != io::ErrorKind::Interrupted {
            return Err(error);
        }
    }
}

pub fn direct_file(path: &Path, write: bool) -> io::Result<File> {
    OpenOptions::new()
        .read(!write)
        .write(write)
        .create(write)
        .truncate(write)
        .mode(0o600)
        .custom_flags(libc::O_DIRECT)
        .open(path)
}

/// Open without following symlinks, preserving existing bytes when writing.
pub fn direct_update_file(path: &Path, write: bool) -> io::Result<File> {
    let mut options = OpenOptions::new();
    options
        .read(true)
        .write(write)
        .custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC | libc::O_DIRECT);
    if write {
        options.create(true).truncate(false);
    }
    options.open(path)
}

pub fn direct_reopen(file: &File) -> io::Result<File> {
    direct_file(
        Path::new(&format!("/proc/self/fd/{}", file.as_raw_fd())),
        false,
    )
}

pub fn release_page_cache(file: &File) {
    unsafe {
        libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED);
    }
}

pub fn page_size() -> usize {
    usize::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) }).unwrap_or(4096)
}

pub fn lower_priority(nice: i32) {
    unsafe {
        let param = std::mem::zeroed();
        libc::sched_setscheduler(0, libc::SCHED_BATCH, &param);
        libc::setpriority(libc::PRIO_PROCESS, 0, nice);
    }
}

pub fn map_host(bytes: usize) -> io::Result<usize> {
    let ptr = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            bytes,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
            -1,
            0,
        )
    };
    if ptr == libc::MAP_FAILED {
        return Err(io::Error::last_os_error());
    }
    // Advise transparent huge pages before faulting so Linux backs the mapping
    // with 2 MiB pages when THP is set to `madvise` rather than faulting 4 KiB
    // pages first via MAP_POPULATE.
    unsafe {
        libc::madvise(ptr, bytes, libc::MADV_HUGEPAGE);
    }
    #[cfg(target_os = "linux")]
    let populated = unsafe { libc::madvise(ptr, bytes, libc::MADV_POPULATE_WRITE) == 0 };
    #[cfg(not(target_os = "linux"))]
    let populated = false;
    if !populated {
        let step = page_size().max(1);
        for offset in (0..bytes).step_by(step) {
            // SAFETY: `offset < bytes` and the mapping is writable.
            unsafe {
                ptr.cast::<u8>().add(offset).write_volatile(0);
            }
        }
    }
    Ok(ptr as usize)
}

/// # Safety
///
/// `address` and `bytes` must describe a mapping made by `map_host` that nothing else
/// references any longer, such as one the driver has already unregistered.
pub unsafe fn unmap_host(address: usize, bytes: usize) {
    unsafe {
        libc::munmap(address as *mut _, bytes);
    }
}

/// Free bytes on the filesystem holding `path`.
pub fn free_space(path: &Path) -> io::Result<u64> {
    let text = std::ffi::CString::new(path.as_os_str().as_encoded_bytes()).map_err(|_| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "record directory path contains a NUL byte",
        )
    })?;
    let mut stats: libc::statvfs = unsafe { std::mem::zeroed() };
    // SAFETY: Both pointers are valid for the call; statvfs fills the struct.
    if unsafe { libc::statvfs(text.as_ptr(), &mut stats) } != 0 {
        return Err(io::Error::other(format!(
            "cannot inspect the filesystem of {}: {}",
            path.display(),
            io::Error::last_os_error()
        )));
    }
    Ok(stats.f_bavail * stats.f_frsize)
}

/// Raise the process soft open-file limit (`RLIMIT_NOFILE`) toward `desired`,
/// bounded by the current hard limit. Never lowers an existing higher soft
/// limit. Returns the resulting soft limit when `getrlimit` succeeds.
pub fn raise_open_file_limit(desired: u64) -> Option<u64> {
    let mut limit: libc::rlimit = unsafe { std::mem::zeroed() };
    // SAFETY: `getrlimit` writes into the provided `rlimit` struct.
    if unsafe { libc::getrlimit(libc::RLIMIT_NOFILE, &mut limit) } != 0 {
        return None;
    }
    let current = limit.rlim_cur as u64;
    if current >= desired {
        return Some(current);
    }
    let max = if limit.rlim_max == libc::RLIM_INFINITY {
        desired
    } else {
        limit.rlim_max as u64
    };
    let target = desired.min(max).min(libc::rlim_t::MAX as u64);
    if target > current {
        let updated = libc::rlimit {
            rlim_cur: target as libc::rlim_t,
            rlim_max: limit.rlim_max,
        };
        // SAFETY: `setrlimit` reads the provided `rlimit` struct.
        if unsafe { libc::setrlimit(libc::RLIMIT_NOFILE, &updated) } == 0 {
            return Some(target);
        }
    }
    Some(current)
}

/// Select the high-capacity CPU subset from `(cpu_id, cpu_capacity)` pairs
/// when the allowed set spans asymmetric core tiers (such as ARM big.LITTLE).
///
/// Returns `None` when the allowed set is homogeneous, contains fewer than two
/// CPUs, has invalid zero capacities, or would collapse below two CPUs.
pub fn select_high_capacity_cpus(allowed_with_capacity: &[(usize, u32)]) -> Option<Vec<usize>> {
    if allowed_with_capacity.len() < 2 {
        return None;
    }
    let mut min_cap = u32::MAX;
    let mut max_cap = 0u32;
    for &(_, cap) in allowed_with_capacity {
        if cap == 0 {
            return None;
        }
        min_cap = min_cap.min(cap);
        max_cap = max_cap.max(cap);
    }
    if min_cap == max_cap {
        return None;
    }
    // Performance cores on asymmetric SoCs can differ by a few percent across
    // clusters (for example, ACPI CPPC capacities 997..1024 vs efficiency 718..731).
    let mut selected: Vec<usize> = allowed_with_capacity
        .iter()
        .filter(|&&(_, cap)| u64::from(cap) * 10 >= u64::from(max_cap) * 9)
        .map(|&(cpu, _)| cpu)
        .collect();
    if selected.len() < 2 {
        // Avoid collapsing multiple busy threads onto a single prime core on
        // three-tier topologies: fall back to all cores above the capacity midpoint.
        let sum = u64::from(min_cap) + u64::from(max_cap);
        selected = allowed_with_capacity
            .iter()
            .filter(|&&(_, cap)| u64::from(cap) * 2 > sum)
            .map(|&(cpu, _)| cpu)
            .collect();
    }
    if selected.len() >= 2 && selected.len() < allowed_with_capacity.len() {
        Some(selected)
    } else {
        None
    }
}

/// Restrict the calling thread to high-capacity CPUs within its current
/// affinity mask on asymmetric Linux systems. No-op on homogeneous CPUs,
/// restricted cpusets that already cover one tier, or non-Linux targets.
#[cfg(target_os = "linux")]
pub fn prefer_high_capacity_cpus() {
    let mut allowed: libc::cpu_set_t = unsafe { std::mem::zeroed() };
    if unsafe { libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut allowed) }
        != 0
    {
        return;
    }
    let max_cpus = std::mem::size_of::<libc::cpu_set_t>() * 8;
    let mut allowed_with_capacity = Vec::new();
    for cpu in 0..max_cpus {
        if unsafe { libc::CPU_ISSET(cpu, &allowed) } {
            let path = format!("/sys/devices/system/cpu/cpu{cpu}/cpu_capacity");
            let Ok(text) = std::fs::read_to_string(&path) else {
                return;
            };
            let Ok(cap) = text.trim().parse::<u32>() else {
                return;
            };
            allowed_with_capacity.push((cpu, cap));
        }
    }
    let Some(selected) = select_high_capacity_cpus(&allowed_with_capacity) else {
        return;
    };
    let mut next: libc::cpu_set_t = unsafe { std::mem::zeroed() };
    for cpu in selected {
        unsafe { libc::CPU_SET(cpu, &mut next) };
    }
    let _ = unsafe { libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &next) };
}

#[cfg(not(target_os = "linux"))]
pub fn prefer_high_capacity_cpus() {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn select_high_capacity_cpus_splits_asymmetric_tiers() {
        let mut gb10 = Vec::new();
        for cpu in 0..5 {
            gb10.push((cpu, 718));
        }
        for cpu in 5..10 {
            gb10.push((cpu, 997));
        }
        for cpu in 10..15 {
            gb10.push((cpu, 731));
        }
        for cpu in 15..19 {
            gb10.push((cpu, 1017));
        }
        gb10.push((19, 1024));
        assert_eq!(
            select_high_capacity_cpus(&gb10),
            Some(vec![5, 6, 7, 8, 9, 15, 16, 17, 18, 19])
        );
    }

    #[test]
    fn select_high_capacity_cpus_is_noop_on_homogeneous_or_single_tier_cpuset() {
        let homogeneous: Vec<_> = (0..16).map(|cpu| (cpu, 1024)).collect();
        assert_eq!(select_high_capacity_cpus(&homogeneous), None);

        let efficiency_only: Vec<_> = (0..5)
            .map(|cpu| (cpu, 718))
            .chain((10..15).map(|cpu| (cpu, 731)))
            .collect();
        assert_eq!(select_high_capacity_cpus(&efficiency_only), None);

        let performance_only: Vec<_> = (5..10)
            .map(|cpu| (cpu, 997))
            .chain((15..19).map(|cpu| (cpu, 1017)))
            .chain(std::iter::once((19, 1024)))
            .collect();
        assert_eq!(select_high_capacity_cpus(&performance_only), None);

        assert_eq!(select_high_capacity_cpus(&[(19, 1024)]), None);
        assert_eq!(select_high_capacity_cpus(&[(0, 0), (1, 1024)]), None);
    }

    #[test]
    fn select_high_capacity_cpus_avoids_single_core_collapse_on_three_tier_soc() {
        let three_tier = vec![
            (0, 400),
            (1, 400),
            (2, 400),
            (3, 400),
            (4, 850),
            (5, 850),
            (6, 850),
            (7, 1024),
        ];
        assert_eq!(
            select_high_capacity_cpus(&three_tier),
            Some(vec![4, 5, 6, 7])
        );
    }

    #[test]
    fn raise_open_file_limit_never_lowers_and_respects_hard_limit() {
        let mut before: libc::rlimit = unsafe { std::mem::zeroed() };
        assert_eq!(unsafe { libc::getrlimit(libc::RLIMIT_NOFILE, &mut before) }, 0);
        let cur = before.rlim_cur as u64;
        assert_eq!(raise_open_file_limit(0), Some(cur));
        assert_eq!(raise_open_file_limit(cur), Some(cur));

        let desired = cur.saturating_add(16);
        let expected_max = if before.rlim_max == libc::RLIM_INFINITY {
            desired
        } else {
            before.rlim_max as u64
        };
        let raised = raise_open_file_limit(desired).expect("getrlimit succeeded");
        assert!(raised >= cur && raised <= desired.min(expected_max));
        // Restore the prior soft limit so other tests in the process see the original value.
        let _ = unsafe { libc::setrlimit(libc::RLIMIT_NOFILE, &before) };
    }

    #[test]
    fn map_host_advises_hugepages_and_prefaults_zeroed_pages() {
        let bytes = 4 << 20;
        let address = map_host(bytes).unwrap();
        let slice = unsafe { std::slice::from_raw_parts(address as *const u8, bytes) };
        assert!(slice.iter().all(|&b| b == 0));
        #[cfg(target_os = "linux")]
        if let Ok(smaps) = std::fs::read_to_string("/proc/self/smaps") {
            let needle = format!("{address:x}-");
            if let Some(start) = smaps.find(&needle) {
                let block = &smaps[start..];
                let end = block[1..]
                    .find('\n')
                    .and_then(|first_nl| {
                        block[first_nl + 1..]
                            .lines()
                            .position(|line| {
                                line.as_bytes().first().is_some_and(u8::is_ascii_hexdigit)
                                    && line.contains('-')
                            })
                            .map(|idx| {
                                block[first_nl + 1..]
                                    .lines()
                                    .take(idx)
                                    .map(|l| l.len() + 1)
                                    .sum::<usize>()
                                    + first_nl
                                    + 1
                            })
                    })
                    .unwrap_or(block.len());
                let vma = &block[..end];
                if let Some(flags) = vma.lines().find(|l| l.starts_with("VmFlags:")) {
                    assert!(
                        flags.split_whitespace().any(|flag| flag == "hg"),
                        "expected MADV_HUGEPAGE (hg) in VmFlags, got: {flags}"
                    );
                }
            }
        }
        unsafe { unmap_host(address, bytes) };
    }
}
