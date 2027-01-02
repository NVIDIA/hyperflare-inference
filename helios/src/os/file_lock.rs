/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Whole-file locks for the core cache and video store.

use std::fs::{self, File, OpenOptions};
use std::io;
use std::path::Path;

use crate::Result;

fn failure(error: io::Error) -> crate::Error {
    error.to_string().into()
}

/// The open file description owns the lock until the guard drops.
#[allow(dead_code)]
pub(crate) struct Lock(pub(crate) File);

#[cfg(unix)]
impl Drop for Lock {
    fn drop(&mut self) {
        // A concurrent `fork()` can briefly inherit this open file description before `execve`
        // closes it via `O_CLOEXEC`. Unlock explicitly so releasing the guard frees the `flock`
        // immediately instead of keeping it held until the child reaches `execve`.
        let _ = flock_retry(&self.0, libc::LOCK_UN);
    }
}

impl Lock {
    #[cfg(feature = "runtime-core")]
    pub(crate) fn shared(path: impl AsRef<Path>) -> Result<Self> {
        let file = open_lock(path.as_ref())?;
        lock(&file, false, true).map_err(failure)?;
        Ok(Self(file))
    }

    #[cfg(feature = "runtime-core")]
    pub(crate) fn exclusive(path: impl AsRef<Path>) -> Result<Self> {
        let file = open_lock(path.as_ref())?;
        lock(&file, true, true).map_err(failure)?;
        Ok(Self(file))
    }

    /// Convert this lock to shared on the same open file description.
    #[cfg(feature = "runtime-core")]
    pub(crate) fn downgrade(self) -> Result<Self> {
        lock(&self.0, false, true).map_err(failure)?;
        // `LockFileEx` adds the shared lock beside the exclusive one instead of converting
        // it; the first unlock of a range holding both releases the exclusive lock.
        #[cfg(windows)]
        unlock(&self.0).map_err(failure)?;
        Ok(self)
    }

    #[cfg(feature = "runtime-core")]
    pub(crate) fn try_shared(path: impl AsRef<Path>) -> Result<Option<Self>> {
        let file = open_lock(path.as_ref())?;
        match lock(&file, false, false) {
            Ok(()) => Ok(Some(Self(file))),
            Err(error) if error.kind() == io::ErrorKind::WouldBlock => Ok(None),
            Err(error) => Err(failure(error)),
        }
    }

    pub(crate) fn try_exclusive(path: impl AsRef<Path>) -> Result<Option<Self>> {
        let file = open_lock(path.as_ref())?;
        match lock(&file, true, false) {
            Ok(()) => Ok(Some(Self(file))),
            Err(error) if error.kind() == io::ErrorKind::WouldBlock => Ok(None),
            Err(error) => Err(failure(error)),
        }
    }
}

fn open_lock(path: &Path) -> Result<File> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(failure)?;
    }
    OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(path)
        .map_err(failure)
}

#[cfg(unix)]
fn flock_retry(file: &File, mode: libc::c_int) -> io::Result<()> {
    use std::os::fd::AsRawFd;
    loop {
        // SAFETY: `file` owns a live open file descriptor for the duration of the call.
        if unsafe { libc::flock(file.as_raw_fd(), mode) } == 0 {
            return Ok(());
        }
        let error = io::Error::last_os_error();
        if error.kind() != io::ErrorKind::Interrupted {
            return Err(error);
        }
    }
}

#[cfg(unix)]
fn lock(file: &File, exclusive: bool, blocking: bool) -> io::Result<()> {
    let mut mode = if exclusive {
        libc::LOCK_EX
    } else {
        libc::LOCK_SH
    };
    if !blocking {
        mode |= libc::LOCK_NB;
    }
    flock_retry(file, mode)
}

#[cfg(windows)]
fn lock(file: &File, exclusive: bool, blocking: bool) -> io::Result<()> {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Foundation::{ERROR_LOCK_VIOLATION, HANDLE};
    use windows_sys::Win32::Storage::FileSystem::{
        LOCKFILE_EXCLUSIVE_LOCK, LOCKFILE_FAIL_IMMEDIATELY, LockFileEx,
    };
    use windows_sys::Win32::System::IO::OVERLAPPED;
    let handle = file.as_raw_handle() as HANDLE;
    let mut overlapped: OVERLAPPED = unsafe { std::mem::zeroed() };
    let mut flags = 0u32;
    if exclusive {
        flags |= LOCKFILE_EXCLUSIVE_LOCK;
    }
    if !blocking {
        flags |= LOCKFILE_FAIL_IMMEDIATELY;
    }
    if unsafe { LockFileEx(handle, flags, 0, u32::MAX, u32::MAX, &mut overlapped) } == 0 {
        let error = io::Error::last_os_error();
        // A conflicting holder refuses LOCKFILE_FAIL_IMMEDIATELY with ERROR_LOCK_VIOLATION;
        // report it as `WouldBlock`, as `flock` reports `LOCK_NB` conflicts.
        if !blocking && error.raw_os_error() == Some(ERROR_LOCK_VIOLATION as i32) {
            return Err(io::ErrorKind::WouldBlock.into());
        }
        return Err(error);
    }
    Ok(())
}

/// Release one lock that `lock` placed over the whole file.
#[cfg(all(windows, feature = "runtime-core"))]
fn unlock(file: &File) -> io::Result<()> {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Foundation::HANDLE;
    use windows_sys::Win32::Storage::FileSystem::UnlockFileEx;
    use windows_sys::Win32::System::IO::OVERLAPPED;
    let mut overlapped: OVERLAPPED = unsafe { std::mem::zeroed() };
    if unsafe { UnlockFileEx(file.as_raw_handle() as HANDLE, 0, u32::MAX, u32::MAX, &mut overlapped) } == 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}
