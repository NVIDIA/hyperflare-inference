/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! RAII file locks with explicit Unix `flock(LOCK_UN)` on drop.
//!
//! On Unix, a concurrent `fork()` inherits open file descriptions until `execve` closes `O_CLOEXEC`
//! descriptors. Closing the parent's descriptor alone does not release an `flock` while the child
//! still holds a duplicate descriptor to the same open file description. Unlocking explicitly in
//! `Drop` releases the lock immediately when the guard ends.

use std::fs::{self, File, OpenOptions};
use std::io;
use std::path::Path;

/// Process-owned advisory file lock that unlocks explicitly on drop on Unix.
pub(crate) struct FileLock(File);

#[cfg(unix)]
impl Drop for FileLock {
    fn drop(&mut self) {
        use std::os::fd::AsRawFd;
        let _ = unsafe { libc::flock(self.0.as_raw_fd(), libc::LOCK_UN) };
    }
}

impl FileLock {
    /// Blocking exclusive lock on `path`, creating parent directories and a private lock file.
    pub(crate) fn exclusive(path: &Path) -> io::Result<Self> {
        let file = open_lock_file(path, true)?;
        lock_file(&file, true, true)?;
        Ok(Self(file))
    }

    /// Blocking shared lock on `path`, creating parent directories and a private lock file.
    pub(crate) fn shared(path: &Path) -> io::Result<Self> {
        let file = open_lock_file(path, true)?;
        lock_file(&file, false, true)?;
        Ok(Self(file))
    }

    /// Non-blocking exclusive lock on `path`, creating parent directories and a private lock file.
    /// Returns `Ok(None)` when another holder owns the lock.
    pub(crate) fn try_exclusive(path: &Path) -> io::Result<Option<Self>> {
        let file = open_lock_file(path, true)?;
        Self::try_exclusive_file(file)
    }

    /// Non-blocking exclusive lock on an already-opened descriptor.
    /// Returns `Ok(None)` when another holder owns the lock.
    pub(crate) fn try_exclusive_file(file: File) -> io::Result<Option<Self>> {
        match lock_file(&file, true, false) {
            Ok(()) => Ok(Some(Self(file))),
            Err(error) if error.kind() == io::ErrorKind::WouldBlock => Ok(None),
            Err(error) => Err(error),
        }
    }

    /// Non-blocking shared lock on `path` for tests.
    #[cfg(test)]
    pub(crate) fn try_shared(path: &Path) -> io::Result<Option<Self>> {
        let file = open_lock_file(path, true)?;
        match lock_file(&file, false, false) {
            Ok(()) => Ok(Some(Self(file))),
            Err(error) if error.kind() == io::ErrorKind::WouldBlock => Ok(None),
            Err(error) => Err(error),
        }
    }
}

pub(crate) fn open_lock_file(path: &Path, create: bool) -> io::Result<File> {
    if create && let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        if create {
            OpenOptions::new()
                .read(true)
                .write(true)
                .create(true)
                .truncate(false)
                .mode(0o600)
                .open(path)
        } else {
            File::open(path)
        }
    }
    #[cfg(windows)]
    {
        if create {
            crate::windows::private_file(path, false)
        } else {
            File::open(path)
        }
    }
}

#[cfg(unix)]
fn lock_file(file: &File, exclusive: bool, blocking: bool) -> io::Result<()> {
    use std::os::fd::AsRawFd;
    let mut mode = if exclusive {
        libc::LOCK_EX
    } else {
        libc::LOCK_SH
    };
    if !blocking {
        mode |= libc::LOCK_NB;
    }
    if unsafe { libc::flock(file.as_raw_fd(), mode) } != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

#[cfg(windows)]
fn lock_file(file: &File, exclusive: bool, blocking: bool) -> io::Result<()> {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Foundation::ERROR_LOCK_VIOLATION;
    use windows_sys::Win32::Storage::FileSystem::{
        LOCKFILE_EXCLUSIVE_LOCK, LOCKFILE_FAIL_IMMEDIATELY, LockFileEx,
    };
    use windows_sys::Win32::System::IO::OVERLAPPED;
    let mut operation: OVERLAPPED = unsafe { std::mem::zeroed() };
    let mut flags = 0u32;
    if exclusive {
        flags |= LOCKFILE_EXCLUSIVE_LOCK;
    }
    if !blocking {
        flags |= LOCKFILE_FAIL_IMMEDIATELY;
    }
    if unsafe { LockFileEx(file.as_raw_handle(), flags, 0, 1, 0, &mut operation) } == 0 {
        let error = io::Error::last_os_error();
        if !blocking && error.raw_os_error() == Some(ERROR_LOCK_VIOLATION as i32) {
            return Err(io::ErrorKind::WouldBlock.into());
        }
        return Err(error);
    }
    Ok(())
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;

    #[test]
    fn drop_releases_flock_even_when_duplicate_descriptor_stays_open() {
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("fork-inherited.lock");
        let lock = FileLock::exclusive(&path).unwrap();
        // Simulate a concurrent `fork()` inheriting the same open file description pre-`execve`.
        let inherited = lock.0.try_clone().unwrap();
        assert!(FileLock::try_exclusive(&path).unwrap().is_none());
        drop(lock);
        // Even while the duplicated descriptor remains open, `Drop` called `LOCK_UN`, so a new
        // opener acquires the lock immediately.
        let reacquired = FileLock::try_exclusive(&path).unwrap();
        assert!(
            reacquired.is_some(),
            "dropping FileLock must unlock the open file description despite inherited descriptors"
        );
        drop(reacquired);
        drop(inherited);
    }
}
