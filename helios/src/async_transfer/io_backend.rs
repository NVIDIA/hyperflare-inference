/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Direct-I/O storage backend for `AsyncTransfer`: Linux `io_uring` with registered files,
//! and a cross-platform `pread` fallback for non-Linux hosts and unit tests.

use std::{
    fs::File,
    io,
    time::{Duration, Instant},
};

use super::scheduler::OpId;

/// Result of one completed asynchronous read operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IoCompletion {
    pub op_id: OpId,
    pub ok: bool,
}

/// Non-blocking direct-I/O reader driving storage transfers into pinned host memory.
pub trait IoBackend: Send {
    /// Enqueue one aligned read of `nbytes` bytes from `file_index` at `file_offset` into `dst`.
    ///
    /// # Safety
    /// `dst` must point to at least `nbytes` writable, aligned bytes that remain live and
    /// unaliased until a matching [`IoCompletion`] is harvested or [`Self::cancel_and_drain`]
    /// returns `true`.
    unsafe fn submit_read(
        &mut self,
        op_id: OpId,
        file_index: u32,
        file_offset: u64,
        dst: *mut u8,
        nbytes: u64,
    ) -> io::Result<()>;

    /// Flush any locally staged submission entries to the kernel without blocking.
    fn flush(&mut self) -> io::Result<()>;

    /// Harvest all currently completed I/O operations without blocking.
    fn poll_completions(&mut self, out: &mut Vec<IoCompletion>) -> io::Result<()>;

    /// Number of submitted reads whose completion has not yet been harvested.
    fn in_flight(&self) -> usize;

    /// Cancel and drain all in-flight reads within `timeout`, appending every harvested
    /// completion to `out`. Returns `true` iff `in_flight() == 0`.
    fn cancel_and_drain(&mut self, timeout: Duration, out: &mut Vec<IoCompletion>) -> bool;
}

#[cfg(target_os = "linux")]
pub mod linux_uring {
    use super::*;
    use io_uring::{IoUring, opcode, types};
    use std::{collections::HashMap, os::fd::AsRawFd};

    const RING_ENTRIES: u32 = 128;

    /// Linux `io_uring` direct-I/O reader with registered fixed file descriptors.
    pub struct IoUringBackend {
        ring: IoUring,
        _files: Vec<File>,
        registered_files: bool,
        raw_fds: Vec<i32>,
        expected: HashMap<OpId, u64>,
        queued_sqes: usize,
    }

    // SAFETY: One worker thread exclusively owns `IoUringBackend`, its file handles, and its ring.
    unsafe impl Send for IoUringBackend {}

    impl IoUringBackend {
        /// Construct a new `io_uring` backend from direct-I/O opened files.
        pub fn new(files: Vec<File>) -> io::Result<Self> {
            let ring = IoUring::new(RING_ENTRIES)?;
            let raw_fds: Vec<i32> = files.iter().map(AsRawFd::as_raw_fd).collect();
            let registered_files = if raw_fds.is_empty() {
                false
            } else {
                ring.submitter().register_files(&raw_fds).is_ok()
            };
            Ok(Self {
                ring,
                _files: files,
                registered_files,
                raw_fds,
                expected: HashMap::new(),
                queued_sqes: 0,
            })
        }

        fn push_read_sqe(
            &mut self,
            op_id: OpId,
            file_index: u32,
            file_offset: u64,
            dst: *mut u8,
            nbytes: u32,
        ) -> io::Result<()> {
            let entry = if self.registered_files {
                opcode::Read::new(types::Fixed(file_index), dst, nbytes)
                    .offset(file_offset)
                    .build()
                    .user_data(op_id)
            } else {
                let fd = *self
                    .raw_fds
                    .get(file_index as usize)
                    .ok_or(io::ErrorKind::InvalidInput)?;
                opcode::Read::new(types::Fd(fd), dst, nbytes)
                    .offset(file_offset)
                    .build()
                    .user_data(op_id)
            };
            // Flush once if the submission queue is momentarily full.
            if self.ring.submission().is_full() {
                self.flush()?;
            }
            // SAFETY: Caller guarantees `dst..dst+nbytes` stays live until completion or drain.
            unsafe {
                self.ring
                    .submission()
                    .push(&entry)
                    .map_err(|_| io::Error::new(io::ErrorKind::WouldBlock, "io_uring SQ full"))?;
            }
            self.queued_sqes += 1;
            Ok(())
        }
    }

    impl IoBackend for IoUringBackend {
        unsafe fn submit_read(
            &mut self,
            op_id: OpId,
            file_index: u32,
            file_offset: u64,
            dst: *mut u8,
            nbytes: u64,
        ) -> io::Result<()> {
            if (file_index as usize) >= self.raw_fds.len() {
                return Err(io::ErrorKind::InvalidInput.into());
            }
            let len_u32 = u32::try_from(nbytes).map_err(|_| io::ErrorKind::InvalidInput)?;
            self.push_read_sqe(op_id, file_index, file_offset, dst, len_u32)?;
            self.expected.insert(op_id, nbytes);
            Ok(())
        }

        fn flush(&mut self) -> io::Result<()> {
            if self.queued_sqes == 0 {
                return Ok(());
            }
            let submitted = self.ring.submit()?;
            self.queued_sqes = self.queued_sqes.saturating_sub(submitted);
            Ok(())
        }

        fn poll_completions(&mut self, out: &mut Vec<IoCompletion>) -> io::Result<()> {
            let mut cq = self.ring.completion();
            for cqe in &mut cq {
                let op_id = cqe.user_data();
                if op_id == 0 {
                    // Internal cancel SQE completion.
                    continue;
                }
                let expected = self.expected.remove(&op_id);
                let result = cqe.result();
                let ok = expected.is_some_and(|want| result >= 0 && (result as u64) == want);
                out.push(IoCompletion { op_id, ok });
            }
            Ok(())
        }

        fn in_flight(&self) -> usize {
            self.expected.len()
        }

        fn cancel_and_drain(&mut self, timeout: Duration, out: &mut Vec<IoCompletion>) -> bool {
            let _ = self.flush();
            if !self.expected.is_empty() {
                // Request asynchronous cancellation for every pending op.
                let pending_ids: Vec<OpId> = self.expected.keys().copied().collect();
                for op_id in pending_ids {
                    let cancel = opcode::AsyncCancel::new(op_id).build().user_data(0);
                    if self.ring.submission().is_full() {
                        let _ = self.ring.submit();
                    }
                    // SAFETY: AsyncCancel references no caller buffer.
                    let _ = unsafe { self.ring.submission().push(&cancel) };
                }
                let _ = self.ring.submit();
            }
            let deadline = Instant::now() + timeout;
            while !self.expected.is_empty() {
                let _ = self.poll_completions(out);
                if self.expected.is_empty() {
                    break;
                }
                if Instant::now() >= deadline {
                    return false;
                }
                let _ = self.ring.submit_and_wait(1);
            }
            true
        }
    }
}

/// Synchronous `pread`-backed fallback for non-Linux targets and non-`O_DIRECT` unit tests.
pub struct PreadBackend {
    files: Vec<File>,
    completed: Vec<IoCompletion>,
}

impl PreadBackend {
    pub fn new(files: Vec<File>) -> Self {
        Self {
            files,
            completed: Vec::new(),
        }
    }
}

impl IoBackend for PreadBackend {
    unsafe fn submit_read(
        &mut self,
        op_id: OpId,
        file_index: u32,
        file_offset: u64,
        dst: *mut u8,
        nbytes: u64,
    ) -> io::Result<()> {
        let file = self
            .files
            .get(file_index as usize)
            .ok_or(io::ErrorKind::InvalidInput)?;
        let len = usize::try_from(nbytes).map_err(|_| io::ErrorKind::InvalidInput)?;
        let mut done = 0usize;
        let mut ok = true;
        while done < len {
            // SAFETY: Caller guarantees `dst..dst+len` is writable for the read duration.
            match unsafe { crate::os::read_at_raw(file, dst.add(done), len - done, file_offset + done as u64) } {
                Ok(0) => {
                    ok = false;
                    break;
                }
                Ok(n) => done += n,
                Err(_) => {
                    ok = false;
                    break;
                }
            }
        }
        self.completed.push(IoCompletion { op_id, ok });
        Ok(())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }

    fn poll_completions(&mut self, out: &mut Vec<IoCompletion>) -> io::Result<()> {
        out.append(&mut self.completed);
        Ok(())
    }

    fn in_flight(&self) -> usize {
        self.completed.len()
    }

    fn cancel_and_drain(&mut self, _timeout: Duration, out: &mut Vec<IoCompletion>) -> bool {
        out.append(&mut self.completed);
        true
    }
}

/// Construct the platform [`IoBackend`] from already-opened direct-I/O file handles.
pub fn from_direct_files(files: Vec<File>) -> io::Result<Box<dyn IoBackend>> {
    #[cfg(target_os = "linux")]
    {
        Ok(Box::new(linux_uring::IoUringBackend::new(files)?))
    }
    #[cfg(not(target_os = "linux"))]
    {
        Ok(Box::new(PreadBackend::new(files)))
    }
}
