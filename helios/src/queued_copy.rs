/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

use crate::Result;
use crate::cuda::{LoadedModule, Stream};
use std::ffi::c_void;

pub(crate) struct QueuedCopy {
    _module: LoadedModule,
    function: usize,
    wait_generation: usize,
}

impl QueuedCopy {
    #[cfg(windows)]
    pub(crate) fn new(stream: &Stream) -> Result<Self> {
        Self::load(stream, include_bytes!(concat!(env!("OUT_DIR"), "/queued_upload_sm89.cubin")))
    }

    #[cfg(any(windows, all(test, feature = "runtime-core")))]
    fn load(stream: &Stream, image: &[u8]) -> Result<Self> {
        let module = stream.load_module(image)?;
        let function = module.function(c"copy_mapped_bytes")?;
        let wait_generation = module.function(c"wait_embedding_generation")?;
        Ok(Self {
            _module: module,
            function,
            wait_generation,
        })
    }

    /// The mapped flag and the host reader that releases this generation outlive the stream.
    pub(crate) unsafe fn wait_for_rows(
        &self,
        stream: &Stream,
        mut flag: usize,
        mut generation: u32,
    ) -> Result<()> {
        let mut args: [*mut c_void; 2] = [(&raw mut flag).cast(), (&raw mut generation).cast()];
        unsafe {
            stream.launch_1d(
                self.wait_generation,
                1,
                1,
                0,
                &mut args,
                "wait for queued embedding rows",
            )
        }
    }

    /// Both address ranges belong to the stream's context and outlive the submission.
    /// The staging owner publishes the source bytes before this kernel can run.
    pub(crate) unsafe fn copy(
        &self,
        stream: &Stream,
        mut dst: usize,
        mut src: usize,
        mut len: usize,
    ) -> Result<()> {
        if len == 0 {
            return Ok(());
        }
        let grid = len.div_ceil(128).min(1024) as u32;
        let mut args: [*mut c_void; 3] = [
            (&raw mut dst).cast(),
            (&raw mut src).cast(),
            (&raw mut len).cast(),
        ];
        unsafe {
            stream.launch_1d(
                self.function,
                grid,
                128,
                0,
                &mut args,
                "copy queued host bytes",
            )
        }
    }
}

#[cfg(all(test, feature = "runtime-core"))]
mod tests {
    use super::*;
    use crate::runtime_core::driver::Driver;
    use std::sync::atomic::{AtomicU32, Ordering};
    use std::time::Duration;

    #[test]
    #[ignore = "requires an SM89 GPU on CUDA device 0"]
    fn queued_rows_wait_for_exact_generation_and_copy_published_bytes() {
        const BYTES: usize = 8193;
        let driver = Driver::load().unwrap();
        let mut ctx = std::ptr::null_mut();
        let mut device = 0;
        let mut dst = 0;
        // SAFETY: All driver outputs are live and have the declared type.
        unsafe {
            driver.check("cuInit", (driver.init)(0)).unwrap();
            driver
                .check("cuDeviceGet", (driver.device)(&mut device, 0))
                .unwrap();
            driver
                .check(
                    "cuCtxCreate_v2",
                    (driver.context_create)(&mut ctx, 0, device),
                )
                .unwrap();
            driver
                .check("cuMemAlloc_v2", (driver.allocate)(&mut dst, BYTES))
                .unwrap();
        }
        {
            let stream = Stream::open(ctx as usize, device).unwrap();
            #[cfg(windows)]
            let kernels = QueuedCopy::new(&stream).unwrap();
            #[cfg(not(windows))]
            let kernels = {
                let image = std::env::temp_dir().join(format!("flare-queued-{}.cubin", std::process::id()));
                let source = concat!(env!("CARGO_MANIFEST_DIR"), "/native/queued_upload_sm89.ptx");
                let status = std::process::Command::new("ptxas")
                    .args(["-arch=sm_89", source, "-o"]).arg(&image).status().unwrap();
                assert!(status.success());
                let bytes = std::fs::read(&image).unwrap();
                std::fs::remove_file(image).unwrap();
                QueuedCopy::load(&stream, &bytes).unwrap()
            };
            let flag = stream.mapped_host_buffer(4).unwrap();
            let mut rows = stream.mapped_host_buffer(BYTES).unwrap();
            let actual = stream.host_buffer(BYTES).unwrap();
            let flag_address = stream.mapped_address(&flag).unwrap();
            let rows_address = stream.mapped_address(&rows).unwrap();
            let done = stream.event().unwrap();
            // SAFETY: CUDA page-aligns this live, four-byte mapped flag.
            let ready = unsafe { AtomicU32::from_ptr(flag.address() as *mut u32) };
            for generation in [1u32, 2, 0x80000001, u32::MAX, 1] {
                ready.store(generation.wrapping_add(1), Ordering::Release);
                rows.bytes_mut().fill(0x5a);
                // SAFETY: These allocations stay live through the event. The exact
                // generation gates all GPU reads of the source, including on wraparound.
                unsafe {
                    kernels
                        .wait_for_rows(&stream, flag_address, generation)
                        .unwrap();
                    kernels
                        .copy(&stream, dst as usize, rows_address, BYTES)
                        .unwrap();
                    stream.download(&actual, dst as usize, BYTES).unwrap();
                }
                stream.record(&done).unwrap();
                std::thread::sleep(Duration::from_millis(25));
                let passed_stale_generation = done.completed().unwrap();
                for (i, byte) in rows.bytes_mut().iter_mut().enumerate() {
                    *byte = (i as u8).wrapping_add(generation as u8);
                }
                ready.store(generation, Ordering::Release);
                done.synchronize().unwrap();
                assert!(!passed_stale_generation);
                assert_eq!(actual.bytes(), rows.bytes());
            }
        }
        // SAFETY: The stream has completed and its owners have been dropped.
        unsafe {
            driver.check("cuMemFree_v2", (driver.free)(dst)).unwrap();
            driver
                .check("cuCtxDestroy_v2", (driver.context_destroy)(ctx))
                .unwrap();
        }
    }
}
