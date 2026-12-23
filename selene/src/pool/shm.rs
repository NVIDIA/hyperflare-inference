/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! The manager's shared-memory regions, mapped and registered by the client.
//!
//! Windows are slices of these regions. The protocol, not the type system,
//! decides which side may touch a window at any moment, so slices are handed
//! out only for the span of one check, hash or copy submission.

use flare_eos as os;

use crate::{Error, Registration, Result};

use super::wire;

enum Owner {
    #[cfg(unix)]
    Mapped,
    /// Private anonymous memory this process owns: the staging of a session
    /// without shared memory.
    Anonymous,
    #[cfg(test)]
    Heap,
}

/// One mapped region. Dropping it unregisters the range, then unmaps it.
pub(crate) struct Region {
    // Declared first so it drops first: unregister before unmapping.
    registration: Option<Box<dyn Registration>>,
    base: usize,
    len: usize,
    owner: Owner,
}

const SHM_ROOT: &str = "/dev/shm/selene";
const SHM_ROOT_PREFIX: &str = "/dev/shm/selene/";

/// Validate POSIX shared-memory path syntax and return the relative path
/// components under `/dev/shm/selene` without OS-dependent `Path` parsing.
pub(crate) fn validate_shm_path_syntax(path: &str) -> std::result::Result<Vec<&str>, String> {
    if path.is_empty() || path.contains('\0') {
        return Err("shared memory path is empty or contains NUL".into());
    }
    if !path.starts_with('/') {
        return Err(format!("shared memory path {path} must be absolute"));
    }
    if path.split('/').any(|segment| segment == "." || segment == "..") {
        return Err(format!(
            "shared memory path {path} must not contain '.' or '..' components"
        ));
    }
    let Some(remainder) = path.strip_prefix(SHM_ROOT_PREFIX) else {
        return Err(format!("shared memory path {path} must be under {SHM_ROOT}"));
    };
    if remainder.is_empty() {
        return Err(format!("shared memory path {path} has no file name"));
    }
    let components: Vec<&str> = remainder.split('/').collect();
    if components.iter().any(|segment| segment.is_empty()) {
        return Err(format!(
            "shared memory path {path} must not contain empty path components"
        ));
    }
    Ok(components)
}

#[cfg(unix)]
fn stat_fd(fd: std::os::fd::RawFd, label: &str) -> Result<libc::stat> {
    let mut st: libc::stat = unsafe { std::mem::zeroed() };
    if unsafe { libc::fstat(fd, &mut st) } != 0 {
        return Err(Error::caused_by(
            format!("cannot stat {label}"),
            std::io::Error::last_os_error(),
        ));
    }
    Ok(st)
}

#[cfg(unix)]
fn open_shm_file_anchored(path: &str) -> Result<std::fs::File> {
    use std::{
        ffi::CString,
        os::fd::{AsRawFd, FromRawFd, OwnedFd},
    };

    let components = validate_shm_path_syntax(path).map_err(Error::new)?;
    let (file_name, dir_components) = components
        .split_last()
        .ok_or_else(|| Error::new(format!("shared memory path {path} has no file name")))?;

    let euid = unsafe { libc::geteuid() };
    let root_cstr = CString::new(SHM_ROOT)
        .map_err(|_| Error::new("shared memory root contains NUL"))?;
    let root_fd = unsafe {
        libc::open(
            root_cstr.as_ptr(),
            libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
        )
    };
    if root_fd < 0 {
        return Err(Error::caused_by(
            format!("cannot open {SHM_ROOT}"),
            std::io::Error::last_os_error(),
        ));
    }
    let mut cur_dir = unsafe { OwnedFd::from_raw_fd(root_fd) };
    let root_stat = stat_fd(cur_dir.as_raw_fd(), SHM_ROOT)?;
    if (root_stat.st_mode & libc::S_IFMT) != libc::S_IFDIR {
        return Err(Error::new(format!("{SHM_ROOT} is not a directory")));
    }
    if root_stat.st_uid != euid
        && !(root_stat.st_uid == 0 && (root_stat.st_mode & libc::S_ISVTX) != 0)
    {
        return Err(Error::new(format!(
            "{SHM_ROOT} is owned by uid {}, expected {euid}",
            root_stat.st_uid
        )));
    }

    for &comp in dir_components {
        let c_comp = CString::new(comp)
            .map_err(|_| Error::new(format!("shared memory component {comp} contains NUL")))?;
        let next_fd = unsafe {
            libc::openat(
                cur_dir.as_raw_fd(),
                c_comp.as_ptr(),
                libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
            )
        };
        if next_fd < 0 {
            return Err(Error::caused_by(
                format!("cannot open shared memory directory {comp} under {path}"),
                std::io::Error::last_os_error(),
            ));
        }
        let next_dir = unsafe { OwnedFd::from_raw_fd(next_fd) };
        let dir_stat = stat_fd(next_dir.as_raw_fd(), comp)?;
        if (dir_stat.st_mode & libc::S_IFMT) != libc::S_IFDIR {
            return Err(Error::new(format!(
                "shared memory parent {comp} is not a directory"
            )));
        }
        if dir_stat.st_uid != euid {
            return Err(Error::new(format!(
                "shared memory directory {comp} is owned by uid {}, expected {euid}",
                dir_stat.st_uid
            )));
        }
        cur_dir = next_dir;
    }

    let c_file = CString::new(*file_name)
        .map_err(|_| Error::new(format!("shared memory path {path} contains NUL")))?;
    let file_fd = unsafe {
        libc::openat(
            cur_dir.as_raw_fd(),
            c_file.as_ptr(),
            libc::O_RDWR | libc::O_NOFOLLOW | libc::O_CLOEXEC | libc::O_NONBLOCK,
        )
    };
    if file_fd < 0 {
        return Err(Error::caused_by(
            format!("cannot open shared memory {path}"),
            std::io::Error::last_os_error(),
        ));
    }
    Ok(unsafe { std::fs::File::from_raw_fd(file_fd) })
}

impl Region {
    /// Map `bytes` of the file at `path` shared and writable. The file must
    /// exist and be at least that long; the client never creates, truncates or
    /// unlinks it.
    #[cfg(unix)]
    pub(crate) fn map(path: &str, bytes: u64) -> Result<Self> {
        use std::os::unix::fs::MetadataExt;

        let file = open_shm_file_anchored(path)?;
        let metadata = file
            .metadata()
            .map_err(|e| Error::caused_by(format!("cannot stat {path}"), e))?;
        if !metadata.is_file() {
            return Err(Error::new(format!(
                "shared memory {path} is not a regular file"
            )));
        }
        let euid = unsafe { libc::geteuid() };
        if metadata.uid() != euid {
            return Err(Error::new(format!(
                "shared memory {path} is owned by uid {}, expected {euid}",
                metadata.uid()
            )));
        }
        let len = usize::try_from(bytes).map_err(|_| Error::new("shared region too large"))?;
        let size = metadata.len();
        if len == 0 || size < bytes {
            return Err(Error::new(format!(
                "shared memory {path} has {size} bytes, expected {bytes}"
            )));
        }
        let address = crate::shared::region::map_file(&file, len)
            .map_err(|e| Error::caused_by(format!("cannot map shared memory {path}"), e))?;
        Ok(Self {
            registration: None,
            base: address as usize,
            len,
            owner: Owner::Mapped,
        })
    }

    #[cfg(not(unix))]
    pub(crate) fn map(_path: &str, _bytes: u64) -> Result<Self> {
        Err(Error::new("shared memory needs a Unix host"))
    }

    /// `bytes` of zeroed private memory.
    pub(crate) fn anonymous(bytes: usize) -> Result<Self> {
        if bytes == 0 {
            return Err(Error::new("a staging region needs some bytes"));
        }
        let base = os::map_host(bytes)
            .map_err(|e| Error::caused_by("cannot map the data channel's staging memory", e))?;
        Ok(Self {
            registration: None,
            base,
            len: bytes,
            owner: Owner::Anonymous,
        })
    }

    /// A zeroed private region, for tests.
    #[cfg(test)]
    pub(crate) fn heap(bytes: usize) -> Self {
        let base = os::allocate_aligned(bytes).unwrap();
        unsafe { std::ptr::write_bytes(base as *mut u8, 0, bytes) };
        Self {
            registration: None,
            base,
            len: bytes,
            owner: Owner::Heap,
        }
    }

    pub(crate) fn register(
        &mut self,
        registrar: &dyn crate::HostRegistrar,
        context: usize,
    ) -> Result<()> {
        self.registration = Some(registrar.register(context, self.base, self.len)?);
        Ok(())
    }

    pub(crate) fn base(&self) -> usize {
        self.base
    }

    pub(crate) fn len(&self) -> usize {
        self.len
    }

    /// The address of `[offset, offset + len)` if it lies inside the region.
    pub(crate) fn address(&self, offset: u64, len: u64) -> Option<usize> {
        let end = offset.checked_add(len)?;
        (end <= self.len as u64).then(|| self.base + offset as usize)
    }

    /// The bytes of a window the caller owns under the protocol.
    pub(crate) fn bytes(&self, offset: u64, len: u64) -> Option<&[u8]> {
        let address = self.address(offset, len)?;
        Some(unsafe { std::slice::from_raw_parts(address as *const u8, len as usize) })
    }

    /// Mutable access, to fill a window in tests.
    #[cfg(test)]
    #[allow(clippy::mut_from_ref)]
    pub(crate) fn bytes_mut(&self, offset: u64, len: u64) -> Option<&mut [u8]> {
        let address = self.address(offset, len)?;
        Some(unsafe { std::slice::from_raw_parts_mut(address as *mut u8, len as usize) })
    }
}

impl Drop for Region {
    fn drop(&mut self) {
        self.registration.take();
        match self.owner {
            #[cfg(unix)]
            Owner::Mapped => unsafe {
                libc::munmap(self.base as *mut _, self.len);
            },
            // SAFETY: made by `map_host`, unregistered just above, referenced by nothing else.
            Owner::Anonymous => unsafe { os::unmap_host(self.base, self.len) },
            #[cfg(test)]
            Owner::Heap => unsafe { os::free_aligned(self.base, self.len) },
        }
    }
}

unsafe impl Send for Region {}
unsafe impl Sync for Region {}

/// The two regions of a session.
pub(crate) struct Regions {
    pub(crate) arena: Region,
    pub(crate) staging: Region,
}

impl Regions {
    pub(crate) fn map(shared: &wire::SharedMemory) -> Result<Self> {
        Ok(Self {
            arena: Region::map(&shared.arena_path, shared.arena_bytes)?,
            staging: Region::map(&shared.staging_path, shared.staging_bytes)?,
        })
    }

    pub(crate) fn get(&self, region: wire::Region) -> Option<&Region> {
        match crate::shared::region::Region::from_u8(region as u8)? {
            crate::shared::region::Region::Arena => Some(&self.arena),
            crate::shared::region::Region::Staging => Some(&self.staging),
        }
    }
}

/// What the first connect attached this process to. It is decided once, while registration is
/// open, and every later connect must find the same.
pub(crate) enum Attachment {
    /// The manager's shared files, mapped and registered.
    Shm {
        shared: wire::SharedMemory,
        regions: std::sync::Arc<Regions>,
    },
    /// This process's own registered staging, for a manager on another host.
    Net,
}

#[cfg(test)]
mod syntax_tests {
    use super::*;

    #[test]
    fn validate_shm_path_syntax_checks_posix_root_and_segments() {
        assert_eq!(
            validate_shm_path_syntax("/dev/shm/selene/pool-a/arena").unwrap(),
            vec!["pool-a", "arena"]
        );
        for bad in [
            "",
            "dev/shm/selene/pool-a/arena",
            "/dev/shm/selene",
            "/dev/shm/selene/",
            "/dev/shm/selene-other/arena",
            "/dev/shm/selene/pool-a/",
            "/dev/shm/selene/pool-a//arena",
            "/dev/shm/selene/./arena",
            "/dev/shm/selene/pool-a/../arena",
            "/dev/shm/selene/pool-a/arena\0extra",
            "/etc/passwd",
        ] {
            assert!(
                validate_shm_path_syntax(bad).is_err(),
                "expected syntax rejection for {bad:?}"
            );
        }
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::path::PathBuf;

    struct DirGuard(PathBuf);
    impl Drop for DirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn region_map_rejects_symlinks_traversal_and_outside_paths_and_maps_regular_file() {
        use std::os::unix::fs::DirBuilderExt;

        let _ = std::fs::DirBuilder::new().mode(0o700).create(SHM_ROOT);
        let dir = std::path::Path::new(SHM_ROOT).join(format!(
            "selene-shm-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::DirBuilder::new()
            .mode(0o700)
            .recursive(true)
            .create(&dir)
            .unwrap();
        let _guard = DirGuard(dir.clone());

        let sub = dir.join("sub");
        std::fs::DirBuilder::new().mode(0o700).create(&sub).unwrap();
        let target = sub.join("arena");
        std::fs::write(&target, vec![0u8; 4096]).unwrap();
        let symlink = dir.join("arena-link");
        std::os::unix::fs::symlink(&target, &symlink).unwrap();
        let dir_symlink = dir.join("sub-link");
        std::os::unix::fs::symlink(&sub, &dir_symlink).unwrap();

        assert!(Region::map(symlink.to_str().unwrap(), 4096).is_err());
        assert!(Region::map(dir_symlink.join("arena").to_str().unwrap(), 4096).is_err());
        assert!(
            Region::map(&format!("{}/../{}", dir.display(), "arena"), 4096).is_err()
        );
        assert!(Region::map("/etc/passwd", 64).is_err());

        let mapped = Region::map(target.to_str().unwrap(), 4096).unwrap();
        assert_eq!(mapped.len(), 4096);
    }
}
