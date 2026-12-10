/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Host operating-system operations for native serving.

pub(crate) use flare_eos::*;

#[cfg(unix)]
pub(crate) fn cuda_library() -> Result<libloading::Library, libloading::Error> {
    unsafe { libloading::Library::new("libcuda.so.1") }
}

#[cfg(windows)]
pub(crate) fn cuda_library() -> Result<libloading::Library, libloading::Error> {
    unsafe {
        libloading::os::windows::Library::load_with_flags(
            "nvcuda.dll",
            windows_sys::Win32::System::LibraryLoader::LOAD_LIBRARY_SEARCH_SYSTEM32,
        )
        .map(Into::into)
    }
}

#[cfg(target_os = "linux")]
fn online_cpus() -> usize {
    let n = unsafe { libc::sysconf(libc::_SC_NPROCESSORS_ONLN) };
    if n > 0 { n as usize } else { 1 }
}

#[cfg(target_os = "linux")]
fn decode_cpu_set(set: &libc::cpu_set_t) -> Vec<usize> {
    let mut cpus = Vec::new();
    for cpu in 0..(libc::CPU_SETSIZE as usize) {
        if unsafe { libc::CPU_ISSET(cpu, set) } {
            cpus.push(cpu);
        }
    }
    cpus
}

/// Process-initial allowed CPU list from `sched_getaffinity`, so `taskset`/cgroup
/// CPU sets (including sparse masks or offlined lower CPUs) are preserved instead
/// of colliding multiple instances onto global CPUs `1..N`.
#[cfg(target_os = "linux")]
fn allowed_cpus() -> &'static [usize] {
    static ALLOWED: std::sync::OnceLock<Vec<usize>> = std::sync::OnceLock::new();
    ALLOWED.get_or_init(|| {
        let mut cpus = Vec::new();
        unsafe {
            let mut set: libc::cpu_set_t = std::mem::zeroed();
            if libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut set) == 0 {
                cpus = decode_cpu_set(&set);
            }
        }
        if cpus.is_empty() {
            cpus.extend(0..online_cpus().min(libc::CPU_SETSIZE as usize));
        }
        cpus
    })
}

#[cfg(target_os = "linux")]
pub(crate) fn pin_current_thread(slot: usize) {
    let allowed = allowed_cpus();
    let Some(&cpu) = (allowed.len() >= 8).then(|| allowed.get(slot)).flatten() else {
        return;
    };
    if cpu >= libc::CPU_SETSIZE as usize {
        return;
    }
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_ZERO(&mut set);
        libc::CPU_SET(cpu, &mut set);
        if libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set) != 0 {
            eprintln!(
                "warning: sched_setaffinity(cpu={cpu}) failed: {}",
                std::io::Error::last_os_error()
            );
        }
    }
}

#[cfg(not(target_os = "linux"))]
pub(crate) fn pin_current_thread(_cpu: usize) {}

#[cfg(target_os = "linux")]
pub(crate) fn unpin_current_thread() {
    let allowed = allowed_cpus();
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        libc::CPU_ZERO(&mut set);
        for &cpu in allowed {
            if cpu < libc::CPU_SETSIZE as usize {
                libc::CPU_SET(cpu, &mut set);
            }
        }
        if libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set) != 0 {
            eprintln!(
                "warning: sched_setaffinity(unpin) failed: {}",
                std::io::Error::last_os_error()
            );
        }
    }
}

#[cfg(not(target_os = "linux"))]
pub(crate) fn unpin_current_thread() {}

#[cfg(unix)]
pub(crate) fn terminal_size() -> (usize, usize) {
    let mut size: libc::winsize = unsafe { std::mem::zeroed() };
    unsafe {
        libc::ioctl(libc::STDERR_FILENO, libc::TIOCGWINSZ, &mut size);
    }
    (
        if size.ws_col == 0 {
            80
        } else {
            size.ws_col as usize
        },
        if size.ws_row == 0 {
            24
        } else {
            size.ws_row as usize
        },
    )
}

#[cfg(windows)]
pub(crate) fn terminal_size() -> (usize, usize) {
    use windows_sys::Win32::System::Console::{
        CONSOLE_SCREEN_BUFFER_INFO, GetConsoleScreenBufferInfo, GetStdHandle, STD_ERROR_HANDLE,
    };
    let mut info: CONSOLE_SCREEN_BUFFER_INFO = unsafe { std::mem::zeroed() };
    if unsafe { GetConsoleScreenBufferInfo(GetStdHandle(STD_ERROR_HANDLE), &mut info) } == 0 {
        return (80, 24);
    }
    (
        (info.srWindow.Right - info.srWindow.Left + 1) as usize,
        (info.srWindow.Bottom - info.srWindow.Top + 1) as usize,
    )
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;

    #[test]
    fn decode_cpu_set_preserves_sparse_ids_at_or_above_online_cpus() {
        let onln = online_cpus();
        let max_id = (libc::CPU_SETSIZE as usize) - 1;
        let expected: Vec<usize> = [
            0,
            onln.min(max_id),
            onln.saturating_add(2).min(max_id),
            max_id,
        ]
        .into_iter()
        .collect::<std::collections::BTreeSet<_>>()
        .into_iter()
        .collect();

        let mut set: libc::cpu_set_t = unsafe { std::mem::zeroed() };
        unsafe {
            libc::CPU_ZERO(&mut set);
            for &cpu in &expected {
                libc::CPU_SET(cpu, &mut set);
            }
        }
        assert_eq!(decode_cpu_set(&set), expected);
    }

    #[test]
    fn unpin_current_thread_restores_multi_cpu_affinity_in_scoped_child() {
        let allowed = allowed_cpus();
        if allowed.len() < 8 {
            return;
        }
        let current_cpus = || {
            let mut set: libc::cpu_set_t = unsafe { std::mem::zeroed() };
            let rc = unsafe {
                libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut set)
            };
            assert_eq!(rc, 0);
            decode_cpu_set(&set)
        };
        std::thread::scope(|outer| {
            outer.spawn(|| {
                pin_current_thread(0);
                let pinned = current_cpus();
                assert_eq!(pinned, vec![allowed[0]]);
                std::thread::scope(|inner| {
                    let inherited = inner.spawn(|| current_cpus()).join().unwrap();
                    assert_eq!(inherited, vec![allowed[0]]);
                    let unpinned = inner
                        .spawn(|| {
                            unpin_current_thread();
                            current_cpus()
                        })
                        .join()
                        .unwrap();
                    assert_eq!(unpinned.as_slice(), allowed);
                });
                unpin_current_thread();
            });
        });
    }
}
