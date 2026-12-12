/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

use super::*;
use crate::{
    execution::OwnedUpload,
    runtime_core::{NativeResources, driver::Driver, test_support},
};

fn uploads(limits: [i32; 4], confidence: f32, reset: bool, terminal: bool, slots: [i32; 4]) -> Vec<OwnedUpload> {
    let mut values = vec![
        ("speculative_prefix_limits", limits.into_iter().flat_map(i32::to_le_bytes).collect()),
        ("test_confidence", [confidence; 12].into_iter().flat_map(f32::to_le_bytes).collect()),
        ("live_rows", 2i32.to_le_bytes().to_vec()),
        ("reset_state", i32::from(reset).to_le_bytes().to_vec()),
        ("terminal_after_round", i32::from(terminal).to_le_bytes().to_vec()),
        ("row_slot_ids", slots.into_iter().flat_map(i32::to_le_bytes).collect()),
        ("row_generations", slots.into_iter().flat_map(|slot| (11 + i64::from(slot)).to_le_bytes()).collect()),
    ];
    values.drain(..).map(|(buffer, bytes)| OwnedUpload { buffer: buffer.into(), offset: 0, bytes }).collect()
}

fn borrowed(owned: &[OwnedUpload]) -> Vec<Upload<'_>> {
    owned.iter().map(|upload| Upload { buffer: &upload.buffer, offset: upload.offset, bytes: &upload.bytes }).collect()
}

#[test]
#[ignore = "requires four assigned CUDA devices and FLARE_THREADED_TEST_CORE"]
fn four_cuda_rank_threads_preserve_two_frames_and_device_continuations() {
    let root = std::path::PathBuf::from(std::env::var_os("FLARE_THREADED_TEST_CORE").expect("fixture directory"));
    let owners: Vec<_> = (0..4).map(|rank| unsafe {
        NativeResources::load(test_support::authorize(root.join(format!("rank-{rank}/core"))), rank).unwrap()
    }).collect();
    let mut manifests: Vec<_> = owners.iter().map(|owner| owner.execution_manifest().unwrap()).collect();
    let root_manifest = manifests.remove(0);
    let pending_buffer = root_manifest.buffer("pending_inputs").unwrap().clone();
    let context = root_manifest.context;
    let completion_capacity = root_manifest.completion_token_capacity;
    let mut executor = unsafe { ThreadedExecutor::new(root_manifest, manifests).unwrap() };
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        for (same_requests, terminal) in [(true, false), (false, false), (true, true)] {
            let slots = [[3, 0, 2, 1], if same_requests { [3, 0, 2, 1] } else { [2, 1, 3, 0] }];
            let limits = [[2, 1, 0, 0], [1, 3, 0, 0]];
            let confidence = [0.75, 0.25];
            let owned = [uploads(limits[0], confidence[0], true, terminal, slots[0]),
                         uploads(limits[1], confidence[1], false, false, slots[1])];
            let first = executor.submit(0, &borrowed(&owned[0]), &[], false).unwrap().unwrap();
            assert_eq!(executor.outstanding(), 1);
            assert!(executor.can_submit(false));
            let deadline = Instant::now() + Duration::from_secs(30);
            let second = executor.submit(0, &borrowed(&owned[1]), &[], false).unwrap().unwrap();
            assert_eq!(second.0, first.0 + 1);
            assert_eq!(executor.outstanding(), 2);
            assert!(!executor.can_submit(false));
            assert!(executor.submit(0, &borrowed(&owned[1]), &[], false).unwrap().is_none());
            for (round, fence) in [first, second].into_iter().enumerate() {
                let completion = loop {
                    assert!(Instant::now() < deadline, "rank completion timed out");
                    if let Some(completion) = executor.poll().unwrap() { break completion; }
                    thread::yield_now();
                };
                assert_eq!(completion.fence, fence);
                assert_eq!(executor.outstanding(), 1 - round);
                assert!(completion.timing.gpu_ns[..4].iter().all(Option::is_some));
                assert_eq!(completion.timing.queued, round != 0);
                let reported = completion.proposal_confidence.unwrap();
                for row in 0..4 {
                    let expected = if row < 2 && !(terminal && round == 1) { confidence[round] } else { 0.0 };
                    assert_eq!(&reported[row][..3], &[expected; 3]);
                    assert_eq!(reported[row].len(), completion_capacity - 1);
                    assert!(reported[row][3..].iter().all(|value| *value == 0.0));
                }
                for row in 0..2 {
                    let record = &completion.records[slots[round][row] as usize];
                    let emitted = if terminal { usize::from(round == 0) } else { limits[round][row] as usize };
                    let predecessor = if round == 1 && same_requests { if terminal { 1 } else { limits[0][row] as usize } } else { 0 };
                    assert_eq!(record.submission_sequence, fence.0 as i64);
                    assert_eq!(record.consumed_tokens, (10 + predecessor + emitted) as i64);
                    assert_eq!(record.generated_tokens, (3 + predecessor + emitted) as i64);
                    assert_eq!(record.vector.as_ref().unwrap().emitted_count, emitted as i64);
                    if terminal { assert_eq!(record.status, 2); }
                }
                for slot in &slots[round][2..] { assert_eq!(completion.records[*slot as usize].status, 0); }
            }
            if !terminal {
                let driver = Driver::load().unwrap();
                let mut bytes = vec![0u8; pending_buffer.nbytes];
                unsafe {
                    driver.check("cuCtxSetCurrent", (driver.context_set)(context as *mut _)).unwrap();
                    driver.check("cuCtxSynchronize", (driver.context_sync)()).unwrap();
                    driver.check("cuMemcpyDtoH_v2", (driver.download)(bytes.as_mut_ptr().cast(), pending_buffer.address as u64, bytes.len())).unwrap();
                }
                let values: Vec<_> = bytes.chunks_exact(8).map(|value| i64::from_le_bytes(value.try_into().unwrap())).collect();
                assert_eq!([values[0], values[8]], if same_requests { [6, 5] } else { [4, 4] });
            }
        }
        let owned = uploads([2, 1, 0, 0], 0.5, true, false, [3, 0, 2, 1]);
        executor.submit(0, &borrowed(&owned), &[], false).unwrap().unwrap();
        let deadline = Instant::now() + Duration::from_secs(30);
        while executor.submit(0, &borrowed(&owned), &[], false).unwrap().is_none() {
            assert!(Instant::now() < deadline, "preparation before shutdown timed out");
            assert!(executor.poll().unwrap().is_none());
            thread::yield_now();
        }
        assert_eq!(executor.outstanding(), 2);
    }));
    let shutdown = executor.close();
    if !shutdown.drained {
        std::mem::forget(owners);
        panic!("rank resources retained after failed drain: {:?}", shutdown.error);
    }
    assert!(shutdown.error.is_none(), "{:?}", shutdown.error);
    result.unwrap();
}

mod synthetic_cuda_fault_tests {
    use super::*;
    use crate::execution::{COMPLETION_METADATA_FIELDS, GraphKind, Upload};
    use crate::runtime_core::driver::{CopyEndpoint, CopyParams, Driver, Handle};
    use std::ptr::null_mut;

    const VECTOR_RECORD_FIELDS: usize = COMPLETION_METADATA_FIELDS + 16;

    fn encoded_completion_template(
        consumed_tokens: i64,
        generated_tokens: i64,
        token_id: i64,
    ) -> Vec<u8> {
        let mut words = vec![0i64; 4 * VECTOR_RECORD_FIELDS];
        for lane in 0..4 {
            let base = lane * VECTOR_RECORD_FIELDS;
            words[base] = 1; // generation
            words[base + 1] = 1; // submission_sequence (overwritten live by graph memcpy node)
            words[base + 2] = consumed_tokens;
            words[base + 3] = generated_tokens;
            words[base + 4] = token_id;
            words[base + 5] = 1; // status: active
            words[base + 6] = 0; // error_code
            words[base + 7] = 0; // reserved
            words[base + 8] = 1; // emitted_count
            words[base + 15] = 1; // verification_width
            words[base + 16] = token_id;
            for idx in 17..VECTOR_RECORD_FIELDS {
                words[base + idx] = -1;
            }
        }
        words.into_iter().flat_map(i64::to_le_bytes).collect()
    }

    fn tokens_payload(vals: [i64; 4]) -> Vec<u8> {
        vals.into_iter().flat_map(i64::to_le_bytes).collect()
    }

    fn tokens_upload(bytes: &[u8], offset: usize) -> [Upload<'_>; 1] {
        [Upload {
            buffer: "tokens",
            offset,
            bytes,
        }]
    }

    struct SyntheticRank {
        driver: Driver,
        context: Handle,
        allocations: Vec<u64>,
        templates: Vec<Handle>,
        executables: Vec<Handle>,
        device_sink: u64,
        manifest: ExecutionManifest,
    }

    impl SyntheticRank {
        fn new(ordinal: i32, diverge_graph1: bool) -> Self {
            let driver = Driver::load().expect("CUDA driver must load");
            let mut device = 0;
            let mut context = null_mut();
            let mut allocations = Vec::new();
            let mut templates = Vec::new();
            let mut executables = Vec::new();

            let slot_bytes = 4 * VECTOR_RECORD_FIELDS * 8;
            let records_bytes = 2 * slot_bytes;

            let alloc = |driver: &Driver, allocations: &mut Vec<u64>, bytes: usize| -> u64 {
                let mut ptr = 0u64;
                unsafe {
                    driver
                        .check("cuMemAlloc_v2", (driver.allocate)(&mut ptr, bytes))
                        .unwrap();
                }
                allocations.push(ptr);
                ptr
            };

            let build_graph = |driver: &Driver,
                               context: Handle,
                               templates: &mut Vec<Handle>,
                               template_src: u64,
                               submission_sequence: u64,
                               completion_records: u64,
                               tokens: u64,
                               device_sink: u64|
             -> Handle {
                let mut graph = null_mut();
                unsafe {
                    driver
                        .check("cuGraphCreate", (driver.graph_create)(&mut graph, 0))
                        .unwrap();
                    let add_copy =
                        |src: u64, dst: u64, width: usize, dep: Option<Handle>| -> Handle {
                            let endpoint = |addr| CopyEndpoint {
                                memory_type: 2,
                                device: addr,
                                pitch: width,
                                height: 1,
                                ..CopyEndpoint::default()
                            };
                            let params = CopyParams {
                                source: endpoint(src),
                                destination: endpoint(dst),
                                width,
                                height: 1,
                                depth: 1,
                            };
                            let mut node = null_mut();
                            let deps = dep.as_ref().map_or(std::ptr::null(), |d| d as *const _);
                            let dep_count = usize::from(dep.is_some());
                            driver
                                .check(
                                    "cuGraphAddMemcpyNode",
                                    (driver.graph_copy)(
                                        &mut node, graph, deps, dep_count, &params, context,
                                    ),
                                )
                                .unwrap();
                            node
                        };
                    // Populate both ring slots with the completion template, then stamp the live
                    // submission_sequence into each lane's word 1 so GraphExecutor validates both
                    // frame slots identically to real execution, and copy uploaded tokens into
                    // device_sink to verify rank-side upload visibility and non-execution on cancel.
                    let slot0 = add_copy(template_src, completion_records, slot_bytes, None);
                    let slot1 = add_copy(
                        template_src,
                        completion_records + slot_bytes as u64,
                        slot_bytes,
                        None,
                    );
                    for lane in 0..4 {
                        let seq_offset = (lane * VECTOR_RECORD_FIELDS + 1) * 8;
                        add_copy(
                            submission_sequence,
                            completion_records + seq_offset as u64,
                            8,
                            Some(slot0),
                        );
                        add_copy(
                            submission_sequence,
                            completion_records + (slot_bytes + seq_offset) as u64,
                            8,
                            Some(slot1),
                        );
                    }
                    add_copy(tokens, device_sink, 32, None);
                }
                templates.push(graph);
                graph
            };

            let instantiate_graph =
                |driver: &Driver, executables: &mut Vec<Handle>, graph: Handle| -> Handle {
                    let mut executable = null_mut();
                    unsafe {
                        driver
                            .check(
                                "cuGraphInstantiateWithFlags",
                                (driver.graph_instantiate)(&mut executable, graph, 0),
                            )
                            .unwrap();
                    }
                    executables.push(executable);
                    executable
                };

            unsafe {
                driver.check("cuInit", (driver.init)(0)).unwrap();
                driver
                    .check("cuDeviceGet", (driver.device)(&mut device, ordinal))
                    .unwrap();
                driver
                    .check(
                        "cuCtxCreate_v2",
                        (driver.context_create)(&mut context, 0, device),
                    )
                    .unwrap();
                driver
                    .check("cuCtxSetCurrent", (driver.context_set)(context))
                    .unwrap();
            }

            let frame_index = alloc(&driver, &mut allocations, 4);
            let submission_sequence = alloc(&driver, &mut allocations, 8);
            let completion_records = alloc(&driver, &mut allocations, records_bytes);
            let tokens = alloc(&driver, &mut allocations, 32);
            let device_sink = alloc(&driver, &mut allocations, 32);
            let normal_template = alloc(&driver, &mut allocations, slot_bytes);

            let normal_bytes = encoded_completion_template(4, 1, 42);
            unsafe {
                driver
                    .check(
                        "cuMemcpyHtoD_v2",
                        (driver.upload)(
                            normal_template,
                            normal_bytes.as_ptr().cast(),
                            normal_bytes.len(),
                        ),
                    )
                    .unwrap();
                driver
                    .check("cuMemsetD8_v2", (driver.zero)(device_sink, 0, 32))
                    .unwrap();
            }

            let normal_graph = build_graph(
                &driver,
                context,
                &mut templates,
                normal_template,
                submission_sequence,
                completion_records,
                tokens,
                device_sink,
            );
            // Manifest::validate requires unique executable handles per graph entry, so instantiate
            // distinct CUgraphExec handles from the shared normal_graph template when graphs match.
            let exec_decode = instantiate_graph(&driver, &mut executables, normal_graph);
            let exec_init = instantiate_graph(&driver, &mut executables, normal_graph);
            let exec_diverge = if diverge_graph1 {
                let divergent_template = alloc(&driver, &mut allocations, slot_bytes);
                let divergent_bytes = encoded_completion_template(5, 1, 42);
                unsafe {
                    driver
                        .check(
                            "cuMemcpyHtoD_v2",
                            (driver.upload)(
                                divergent_template,
                                divergent_bytes.as_ptr().cast(),
                                divergent_bytes.len(),
                            ),
                        )
                        .unwrap();
                }
                let divergent_graph = build_graph(
                    &driver,
                    context,
                    &mut templates,
                    divergent_template,
                    submission_sequence,
                    completion_records,
                    tokens,
                    device_sink,
                );
                instantiate_graph(&driver, &mut executables, divergent_graph)
            } else {
                instantiate_graph(&driver, &mut executables, normal_graph)
            };

            let mut manifest = super::super::super::tests::manifest();
            // Verify every patched manifest buffer name and byte length matches our CUDA allocations
            // so GraphExecutor cannot issue out-of-bounds device copies or readbacks.
            let expected_buffers = [
                ("frame_index", 4, frame_index),
                ("submission_sequence", 8, submission_sequence),
                ("completion_records", records_bytes, completion_records),
                ("tokens", 32, tokens),
            ];
            assert_eq!(manifest.buffers.len(), expected_buffers.len());
            for (buf, (name, nbytes, address)) in manifest.buffers.iter_mut().zip(expected_buffers)
            {
                assert_eq!((buf.name.as_str(), buf.nbytes), (name, nbytes));
                buf.address = address as usize;
            }

            manifest.context = context as usize;
            manifest.device = device;
            assert_eq!(manifest.graphs.len(), 1);
            manifest.graphs[0].handle = exec_decode as usize;
            let mut diverge_graph = manifest.graphs[0].clone();
            diverge_graph.name = "diverge".into();
            diverge_graph.handle = exec_diverge as usize;
            manifest.graphs.push(diverge_graph);
            let mut init_graph = manifest.graphs[0].clone();
            init_graph.name = "init".into();
            init_graph.kind = GraphKind::Init;
            init_graph.handle = exec_init as usize;
            manifest.graphs.push(init_graph);
            manifest
                .validate()
                .expect("synthetic manifest must validate");

            Self {
                driver,
                context,
                allocations,
                templates,
                executables,
                device_sink,
                manifest,
            }
        }

        fn read_device_sink(&self) -> [i64; 4] {
            let mut bytes = [0u8; 32];
            unsafe {
                self.driver
                    .check("cuCtxSetCurrent", (self.driver.context_set)(self.context))
                    .unwrap();
                self.driver
                    .check("cuCtxSynchronize", (self.driver.context_sync)())
                    .unwrap();
                self.driver
                    .check(
                        "cuMemcpyDtoH_v2",
                        (self.driver.download)(
                            bytes.as_mut_ptr().cast(),
                            self.device_sink,
                            bytes.len(),
                        ),
                    )
                    .unwrap();
            }
            let mut out = [0i64; 4];
            for (slot, chunk) in out.iter_mut().zip(bytes.as_chunks::<8>().0) {
                *slot = i64::from_le_bytes(*chunk);
            }
            out
        }

        /// Synchronize the rank CUDA context first and only destroy resources if sync succeeds;
        /// verify every CUDA destroy/free/context-destroy status code.
        fn release_after_sync(&mut self) {
            if self.context.is_null() {
                return;
            }
            let context = std::mem::replace(&mut self.context, null_mut());
            unsafe {
                // Never free allocations or destroy contexts if bind or synchronize fails.
                self.driver
                    .check("cuCtxSetCurrent", (self.driver.context_set)(context))
                    .expect("cuCtxSetCurrent failed during teardown; retaining GPU resources");
                self.driver
                    .check("cuCtxSynchronize", (self.driver.context_sync)())
                    .expect("cuCtxSynchronize failed during teardown; retaining GPU resources");
                for exec in self.executables.drain(..).rev() {
                    self.driver
                        .check("cuGraphExecDestroy", (self.driver.executable_destroy)(exec))
                        .unwrap();
                }
                for graph in self.templates.drain(..).rev() {
                    self.driver
                        .check("cuGraphDestroy", (self.driver.graph_destroy)(graph))
                        .unwrap();
                }
                for ptr in self.allocations.drain(..).rev() {
                    self.driver
                        .check("cuMemFree_v2", (self.driver.free)(ptr))
                        .unwrap();
                }
                self.driver
                    .check("cuCtxDestroy_v2", (self.driver.context_destroy)(context))
                    .unwrap();
            }
        }
    }

    impl Drop for SyntheticRank {
        fn drop(&mut self) {
            // On panic unwind, retain GPU resources rather than freeing allocations that live
            // peer threads may still reference.
            if !std::thread::panicking() {
                self.release_after_sync();
            }
        }
    }

    fn require_four_cuda_devices() {
        let driver = Driver::load().expect("CUDA driver must load");
        let count = driver
            .visible_device_uuids()
            .expect("CUDA device enumeration must succeed")
            .len();
        assert!(
            count >= 4,
            "expected at least 4 assigned CUDA devices, found {count}"
        );
    }

    fn four_rank_executor(diverge_rank: Option<i32>) -> (Vec<SyntheticRank>, ThreadedExecutor) {
        let ranks: Vec<_> = (0..4)
            .map(|d| SyntheticRank::new(d, diverge_rank == Some(d)))
            .collect();
        let mut manifests: Vec<_> = ranks.iter().map(|r| r.manifest.clone()).collect();
        let root_manifest = manifests.remove(0);
        let executor = unsafe { ThreadedExecutor::new(root_manifest, manifests).unwrap() };
        (ranks, executor)
    }

    fn poll_with_deadline<T>(
        executor: &mut ThreadedExecutor,
        timeout_msg: &str,
        mut handle: impl FnMut(Result<Option<FrameCompletion>>) -> Option<T>,
    ) -> T {
        let deadline = Instant::now() + Duration::from_secs(30);
        loop {
            assert!(Instant::now() < deadline, "{timeout_msg}");
            if let Some(value) = handle(executor.poll()) {
                return value;
            }
            thread::yield_now();
        }
    }

    fn poll_until_completion(executor: &mut ThreadedExecutor) -> FrameCompletion {
        poll_with_deadline(executor, "timed out waiting for 4-GPU completion", |res| {
            res.unwrap()
        })
    }

    fn poll_until_error(executor: &mut ThreadedExecutor, context: &str) -> String {
        poll_with_deadline(executor, context, |res| match res {
            Ok(None) => None,
            Ok(Some(c)) => panic!("{context}: got unexpected completion {:?}", c.fence),
            Err(error) => Some(error.to_string()),
        })
    }

    fn close_and_assert_clean(mut executor: ThreadedExecutor, context: &str) {
        let shutdown = executor.close();
        assert!(
            shutdown.drained && shutdown.error.is_none(),
            "{context}: {shutdown:?}"
        );
        assert!(
            executor.0.peers.iter().all(|peer| peer.thread.is_none()),
            "{context}: all peer rank threads must join on clean close"
        );
        drop(executor);
    }

    fn close_and_assert_poisoned(mut executor: ThreadedExecutor, context: &str) {
        let shutdown = executor.close();
        assert!(
            !shutdown.drained && shutdown.error.is_some(),
            "{context}: {shutdown:?}"
        );
        assert!(
            executor.0.peers.iter().all(|peer| peer.thread.is_none()),
            "{context}: all peer rank threads must join on poisoned close"
        );
        drop(executor);
    }

    #[test]
    #[ignore = "requires four assigned CUDA devices"]
    fn four_assigned_cuda_devices_pipeline_backpressure_and_drain() {
        require_four_cuda_devices();
        let (ranks, mut executor) = four_rank_executor(None);

        let p1 = tokens_payload([101, 102, 103, 104]);
        let p2 = tokens_payload([201, 202, 203, 204]);
        let u1 = tokens_upload(&p1, 0);
        let u2 = tokens_upload(&p2, 0);

        // Frame 1 in flight -> grammar barrier and non-pipelining Init barrier return Ok(None)
        // without poisoning, while a second pipelining frame succeeds (2-deep pipeline).
        let f1 = executor.submit(0, &u1, &[], false).unwrap().unwrap();
        assert_eq!(executor.outstanding(), 1);
        assert!(executor.submit(0, &u2, &[], true).unwrap().is_none());
        assert!(executor.submit(2, &u2, &[], false).unwrap().is_none());

        let f2 = executor.submit(0, &u2, &[], false).unwrap().unwrap();
        assert_eq!(f2.0, f1.0 + 1);
        assert_eq!(executor.outstanding(), 2);
        // 2-deep pipeline full -> local backpressure returns Ok(None).
        assert!(executor.submit(0, &u2, &[], false).unwrap().is_none());

        let c1 = poll_until_completion(&mut executor);
        assert_eq!(c1.fence, f1);
        assert!(!c1.timing.queued);
        assert!(c1.timing.gpu_ns[..4].iter().all(Option::is_some));
        let c2 = poll_until_completion(&mut executor);
        assert_eq!(c2.fence, f2);
        assert!(c2.timing.queued);
        assert!(c2.timing.gpu_ns[..4].iter().all(Option::is_some));

        // Enqueue 2 frames and call close() immediately (in-flight shutdown drain): verify
        // close() drains cleanly and every participating GPU observes the final frame upload.
        let final_vals = [901, 902, 903, 904];
        let final_payload = tokens_payload(final_vals);
        let u_final = tokens_upload(&final_payload, 0);
        executor.submit(0, &u1, &[], false).unwrap().unwrap();
        executor.submit(0, &u_final, &[], false).unwrap().unwrap();
        assert_eq!(executor.outstanding(), 2);

        close_and_assert_clean(executor, "pipeline drain");
        for (rank_idx, rank) in ranks.iter().enumerate() {
            assert_eq!(
                rank.read_device_sink(),
                final_vals,
                "rank {rank_idx} device sink did not observe final drained frame upload"
            );
        }
    }

    #[test]
    #[ignore = "requires four assigned CUDA devices"]
    fn four_assigned_cuda_devices_validation_failure_and_poison_shutdown() {
        require_four_cuda_devices();

        // 1. Invalid upload rejected during local validation while a valid frame is in flight:
        //    does not corrupt or poison the in-flight frame; close() drains cleanly.
        {
            let (_ranks, mut executor) = four_rank_executor(None);

            let payload = tokens_payload([11, 22, 33, 44]);
            let valid = tokens_upload(&payload, 0);
            let f1 = executor.submit(0, &valid, &[], false).unwrap().unwrap();

            let bad = tokens_upload(&payload, 32);
            assert!(executor.submit(0, &bad, &[], false).is_err());

            let c1 = poll_until_completion(&mut executor);
            assert_eq!(c1.fence, f1);
            close_and_assert_clean(executor, "local validation rejection");
        }

        // 2. Post-enqueue peer agreement mismatch on real 4-GPU hardware (with a second
        //    pipelined frame in flight) poisons executor and returns drained=false on close()
        //    while cleanly joining all participating peer rank threads.
        {
            let (_ranks, mut executor) = four_rank_executor(Some(1));

            let payload1 = tokens_payload([77, 78, 79, 80]);
            let payload2 = tokens_payload([81, 82, 83, 84]);
            let uploads1 = tokens_upload(&payload1, 0);
            let uploads2 = tokens_upload(&payload2, 0);
            executor.submit(1, &uploads1, &[], false).unwrap().unwrap();
            executor.submit(0, &uploads2, &[], false).unwrap().unwrap();
            assert_eq!(executor.outstanding(), 2);

            let err = poll_until_error(&mut executor, "expected rank 1 agreement mismatch");
            assert!(err.contains("rank 1:"), "{err}");
            assert!(!executor.can_submit(false));
            assert!(executor.submit(0, &uploads1, &[], false).is_err());
            assert!(executor.poll().is_err());

            close_and_assert_poisoned(executor, "agreement mismatch poison");
        }
    }

    #[test]
    #[ignore = "requires four assigned CUDA devices"]
    fn four_assigned_cuda_devices_coordinate_step_cancel_peer_validation_and_local_submit_failure()
    {
        require_four_cuda_devices();

        // 1. Injected coordinate_step cancel (DecisionEvent::Cancel): peers validate and ack
        //    ready on real GPUs, local_validate returns Ok(None), ring.cancel(epoch) delivers
        //    DecisionEvent::Cancel and awaits peer cancel acks, advancing next_epoch cleanly
        //    so a subsequent real 4-GPU step commits and drains cleanly.
        {
            let (ranks, mut executor) = four_rank_executor(None);

            let cancel_payload = tokens_payload([-1, -2, -3, -4]);
            let cancel_uploads = tokens_upload(&cancel_payload, 0);
            let fence = executor.next_fence().unwrap();
            assert_eq!(executor.0.next_epoch, 1);
            let cancelled = unsafe {
                let peers = &executor.0.peers;
                coordinate_step(
                    &executor.0.ring,
                    peers.len(),
                    &mut executor.0.next_epoch,
                    fence,
                    0,
                    false,
                    &cancel_uploads,
                    TIMEOUT,
                    || ThreadedCoordinator::<GraphExecutor>::surface_peer_error(peers),
                    &mut executor.0.local,
                    |_| Ok(None),
                    |_| panic!("local_submit must not run after coordinate_step cancel"),
                )
            }
            .unwrap();
            assert!(cancelled.is_none());
            assert_eq!(executor.0.next_epoch, 2);
            assert_eq!(executor.outstanding(), 0);

            // Prove neither rank 0 nor any peer launched the cancelled epoch before submitting
            // the follow-up committed step with a distinct payload.
            for (rank_idx, rank) in ranks.iter().enumerate() {
                assert_eq!(
                    rank.read_device_sink(),
                    [0i64; 4],
                    "rank {rank_idx} executed cancelled step instead of honoring DecisionEvent::Cancel"
                );
            }
            // read_device_sink() leaves ranks[3].context bound on the main thread; restore
            // ranks[0].context before rank 0 launches its follow-up CUDA graph.
            unsafe {
                ranks[0]
                    .driver
                    .check(
                        "cuCtxSetCurrent",
                        (ranks[0].driver.context_set)(ranks[0].context),
                    )
                    .unwrap();
            }

            let vals = [31, 32, 33, 34];
            let payload = tokens_payload(vals);
            let uploads = tokens_upload(&payload, 0);
            let f1 = executor.submit(0, &uploads, &[], false).unwrap().unwrap();
            let c1 = poll_until_completion(&mut executor);
            assert_eq!(c1.fence, f1);
            assert!(c1.timing.gpu_ns[..4].iter().all(Option::is_some));

            close_and_assert_clean(executor, "post-cancel commit");
            for (rank_idx, rank) in ranks.iter().enumerate() {
                assert_eq!(
                    rank.read_device_sink(),
                    vals,
                    "rank {rank_idx} did not observe post-cancel committed payload"
                );
            }
        }

        // 2. Peer-thread validation failure via direct coordinate_step (bypassing rank 0 local
        //    pre-validation) while a prior frame is in flight: peer rank_loop threads reject the
        //    invalid upload, signal peer exit, drain the prior in-flight GPU frame, and close()
        //    joins all peer threads while preserving the prior frame on all 4 GPUs.
        {
            let (ranks, mut executor) = four_rank_executor(None);

            let prior_vals = [41, 42, 43, 44];
            let prior_payload = tokens_payload(prior_vals);
            let valid = tokens_upload(&prior_payload, 0);
            executor.submit(0, &valid, &[], false).unwrap().unwrap();

            let bad = tokens_upload(&prior_payload, 32);
            let fence = executor.next_fence().unwrap();
            let peer_err = unsafe {
                let peers = &executor.0.peers;
                coordinate_step(
                    &executor.0.ring,
                    peers.len(),
                    &mut executor.0.next_epoch,
                    fence,
                    0,
                    false,
                    &bad,
                    TIMEOUT,
                    || ThreadedCoordinator::<GraphExecutor>::surface_peer_error(peers),
                    &mut executor.0.local,
                    |_| panic!("local_validate must not run after peer validation failure"),
                    |_| panic!("local_submit must not run after peer validation failure"),
                )
            }
            .unwrap_err();
            assert!(
                peer_err
                    .to_string()
                    .contains("unaligned or out-of-range upload: tokens"),
                "{peer_err}"
            );
            executor.0.poison = Some(peer_err);

            close_and_assert_poisoned(executor, "peer validation failure");
            for (rank_idx, rank) in ranks.iter().enumerate() {
                assert_eq!(
                    rank.read_device_sink(),
                    prior_vals,
                    "rank {rank_idx} did not preserve prior in-flight frame through peer validation failure"
                );
            }
        }

        // 3. Failure at local_submit after ring.commit publishes the step to peers: rank 0 never
        //    executes (sink stays zeroed), while ring.request_drain still lets every committed
        //    peer execute and drain its CUDA graph before joining on close().
        {
            let (ranks, mut executor) = four_rank_executor(None);

            let committed_vals = [55, 66, 77, 88];
            let committed_payload = tokens_payload(committed_vals);
            let uploads = tokens_upload(&committed_payload, 0);
            let fence = executor.next_fence().unwrap();
            let local_err = unsafe {
                let peers = &executor.0.peers;
                coordinate_step(
                    &executor.0.ring,
                    peers.len(),
                    &mut executor.0.next_epoch,
                    fence,
                    0,
                    false,
                    &uploads,
                    TIMEOUT,
                    || ThreadedCoordinator::<GraphExecutor>::surface_peer_error(peers),
                    &mut executor.0.local,
                    |exec| exec.validate_submission(0, &uploads, &[], false),
                    |_| Err(invalid("injected local submit failure")),
                )
            }
            .unwrap_err();
            assert!(
                local_err
                    .to_string()
                    .contains("injected local submit failure"),
                "{local_err}"
            );
            executor.0.poison = Some(local_err);

            close_and_assert_poisoned(executor, "local submit failure");
            assert_eq!(
                ranks[0].read_device_sink(),
                [0i64; 4],
                "rank 0 must not execute when local_submit fails"
            );
            for (rank_idx, rank) in ranks.iter().enumerate().skip(1) {
                assert_eq!(
                    rank.read_device_sink(),
                    committed_vals,
                    "peer rank {rank_idx} did not drain committed frame after local submit failure"
                );
            }
        }
    }

    #[test]
    #[ignore = "requires four assigned CUDA devices"]
    fn four_assigned_cuda_devices_repeated_lifecycle_teardown() {
        require_four_cuda_devices();
        // Exercise two full 4-GPU create -> execute -> drain -> checked resource/context destroy
        // -> Driver drop cycles (Drop invokes SyntheticRank::release_after_sync).
        for round in 0..2 {
            let (ranks, mut executor) = four_rank_executor(None);
            let payload = tokens_payload([round as i64 + 1, 2, 3, 4]);
            let uploads = tokens_upload(&payload, 0);
            let fence = executor.submit(0, &uploads, &[], false).unwrap().unwrap();
            let completion = poll_until_completion(&mut executor);
            assert_eq!(completion.fence, fence);

            close_and_assert_clean(executor, &format!("round {round}"));
            drop(ranks);
        }
    }
}

mod two_gpu_kv_zeroing_cuda_tests {
    use super::*;
    use crate::{
        Error, ExecutionError,
        cache::PageId,
        execution::{
            COMPLETION_METADATA_FIELDS, GraphExecutor, GraphKind, TensorParallelExecutor, Upload,
            parallel::serve_rank,
        },
        runtime_core::driver::{CopyEndpoint, CopyParams, Driver, Handle},
    };
    use std::ptr::null_mut;

    const VECTOR_RECORD_FIELDS: usize = COMPLETION_METADATA_FIELDS + 16;
    const KV_PAGES: usize = 8;
    const PAGE_BYTES: usize = 4096;
    const PLANE_BYTES: usize = KV_PAGES * PAGE_BYTES;
    const PLANE_K_NAN: u8 = 0x7F;
    const PLANE_V_NAN: u8 = 0xFF;

    fn encoded_completion_template() -> Vec<u8> {
        let mut words = vec![0i64; 4 * VECTOR_RECORD_FIELDS];
        for lane in 0..4 {
            let base = lane * VECTOR_RECORD_FIELDS;
            words[base] = 1; // generation
            words[base + 1] = 1; // submission_sequence (overwritten live by graph)
            words[base + 2] = 4; // consumed_tokens
            words[base + 3] = 1; // generated_tokens
            words[base + 4] = 42; // token_id
            words[base + 5] = 1; // status: active
            words[base + 6] = 0; // error_code
            words[base + 7] = 0; // reserved
            words[base + 8] = 1; // emitted_count
            words[base + 15] = 1; // verification_width
            words[base + 16] = 42;
            for idx in 17..VECTOR_RECORD_FIELDS {
                words[base + idx] = -1;
            }
        }
        words.into_iter().flat_map(i64::to_le_bytes).collect()
    }

    fn tokens_payload(vals: [i64; 4]) -> Vec<u8> {
        vals.into_iter().flat_map(i64::to_le_bytes).collect()
    }

    struct SyntheticKvRank {
        driver: Driver,
        context: Handle,
        allocations: Vec<u64>,
        templates: Vec<Handle>,
        executables: Vec<Handle>,
        plane_k: u64,
        plane_v: u64,
        captured_k: u64,
        captured_v: u64,
        manifest: ExecutionManifest,
    }

    impl SyntheticKvRank {
        fn new(ordinal: i32) -> Self {
            let driver = Driver::load().expect("CUDA driver must load");
            let mut device = 0;
            let mut context = null_mut();
            let mut allocations = Vec::new();
            let mut templates = Vec::new();
            let mut executables = Vec::new();

            let slot_bytes = 4 * VECTOR_RECORD_FIELDS * 8;
            let records_bytes = 2 * slot_bytes;

            let alloc = |driver: &Driver, allocations: &mut Vec<u64>, bytes: usize| -> u64 {
                let mut ptr = 0u64;
                unsafe {
                    driver
                        .check("cuMemAlloc_v2", (driver.allocate)(&mut ptr, bytes))
                        .unwrap();
                }
                allocations.push(ptr);
                ptr
            };

            unsafe {
                driver.check("cuInit", (driver.init)(0)).unwrap();
                driver
                    .check("cuDeviceGet", (driver.device)(&mut device, ordinal))
                    .unwrap();
                driver
                    .check(
                        "cuCtxCreate_v2",
                        (driver.context_create)(&mut context, 0, device),
                    )
                    .unwrap();
                driver
                    .check("cuCtxSetCurrent", (driver.context_set)(context))
                    .unwrap();
            }

            let frame_index = alloc(&driver, &mut allocations, 4);
            let submission_sequence = alloc(&driver, &mut allocations, 8);
            let completion_records = alloc(&driver, &mut allocations, records_bytes);
            let tokens = alloc(&driver, &mut allocations, 32);
            let device_sink = alloc(&driver, &mut allocations, 32);
            let normal_template = alloc(&driver, &mut allocations, slot_bytes);
            let state_rows = alloc(&driver, &mut allocations, 4096);
            let plane_k = alloc(&driver, &mut allocations, PLANE_BYTES);
            let plane_v = alloc(&driver, &mut allocations, PLANE_BYTES);
            let captured_k = alloc(&driver, &mut allocations, PLANE_BYTES);
            let captured_v = alloc(&driver, &mut allocations, PLANE_BYTES);

            let template_bytes = encoded_completion_template();
            unsafe {
                driver
                    .check(
                        "cuMemcpyHtoD_v2",
                        (driver.upload)(
                            normal_template,
                            template_bytes.as_ptr().cast(),
                            template_bytes.len(),
                        ),
                    )
                    .unwrap();
                driver
                    .check("cuMemsetD8_v2", (driver.zero)(device_sink, 0, 32))
                    .unwrap();
                driver
                    .check("cuMemsetD8_v2", (driver.zero)(state_rows, 0, 4096))
                    .unwrap();
            }

            // Capture a CUDA graph that writes valid completion records AND copies both KV cache
            // planes into `captured_{k,v}` during `cuGraphLaunch`, proving that in-stream
            // `cuMemsetD8Async` clearing happens strictly before the graph reads KV pages.
            let mut graph = null_mut();
            let mut exec_decode = null_mut();
            unsafe {
                driver
                    .check("cuGraphCreate", (driver.graph_create)(&mut graph, 0))
                    .unwrap();
                let add_copy = |src: u64, dst: u64, width: usize, dep: Option<Handle>| -> Handle {
                    let endpoint = |addr| CopyEndpoint {
                        memory_type: 2,
                        device: addr,
                        pitch: width,
                        height: 1,
                        ..CopyEndpoint::default()
                    };
                    let params = CopyParams {
                        source: endpoint(src),
                        destination: endpoint(dst),
                        width,
                        height: 1,
                        depth: 1,
                    };
                    let mut node = null_mut();
                    let deps = dep.as_ref().map_or(std::ptr::null(), |d| d as *const _);
                    let dep_count = usize::from(dep.is_some());
                    driver
                        .check(
                            "cuGraphAddMemcpyNode",
                            (driver.graph_copy)(
                                &mut node, graph, deps, dep_count, &params, context,
                            ),
                        )
                        .unwrap();
                    node
                };
                let slot0 = add_copy(normal_template, completion_records, slot_bytes, None);
                let slot1 = add_copy(
                    normal_template,
                    completion_records + slot_bytes as u64,
                    slot_bytes,
                    None,
                );
                for lane in 0..4 {
                    let seq_offset = (lane * VECTOR_RECORD_FIELDS + 1) * 8;
                    add_copy(
                        submission_sequence,
                        completion_records + seq_offset as u64,
                        8,
                        Some(slot0),
                    );
                    add_copy(
                        submission_sequence,
                        completion_records + (slot_bytes + seq_offset) as u64,
                        8,
                        Some(slot1),
                    );
                }
                add_copy(tokens, device_sink, 32, None);
                add_copy(plane_k, captured_k, PLANE_BYTES, None);
                add_copy(plane_v, captured_v, PLANE_BYTES, None);
                driver
                    .check(
                        "cuGraphInstantiateWithFlags",
                        (driver.graph_instantiate)(&mut exec_decode, graph, 0),
                    )
                    .unwrap();
            }
            templates.push(graph);
            executables.push(exec_decode);

            let mut manifest = super::super::super::tests::manifest();
            let expected_buffers = [
                ("frame_index", 4, frame_index),
                ("submission_sequence", 8, submission_sequence),
                ("completion_records", records_bytes, completion_records),
                ("tokens", 32, tokens),
            ];
            assert_eq!(manifest.buffers.len(), expected_buffers.len());
            for (buf, (name, nbytes, address)) in manifest.buffers.iter_mut().zip(expected_buffers)
            {
                assert_eq!((buf.name.as_str(), buf.nbytes), (name, nbytes));
                buf.address = address as usize;
            }
            manifest.context = context as usize;
            manifest.device = device;
            manifest.graphs[0].kind = GraphKind::Decode;
            manifest.graphs[0].handle = exec_decode as usize;
            manifest.cache = Some(flare_selene::CacheGeometry {
                page_tokens: 64,
                page_capacity: KV_PAGES as u64,
                row_capacity: 4,
                row: flare_selene::Plane {
                    name: "state_rows".into(),
                    address: state_rows,
                    unit_bytes: 1024,
                },
                planes: vec![
                    flare_selene::Plane {
                        name: "kv_k".into(),
                        address: plane_k,
                        unit_bytes: PAGE_BYTES as u64,
                    },
                    flare_selene::Plane {
                        name: "kv_v".into(),
                        address: plane_v,
                        unit_bytes: PAGE_BYTES as u64,
                    },
                ],
                snapshot_pages: Vec::new(),
                codec_fields: Vec::new(),
                placement: Default::default(),
            });
            manifest.validate().expect("synthetic KV manifest must validate");

            Self {
                driver,
                context,
                allocations,
                templates,
                executables,
                plane_k,
                plane_v,
                captured_k,
                captured_v,
                manifest,
            }
        }

        fn bind_context(&self) {
            unsafe {
                self.driver
                    .check("cuCtxSetCurrent", (self.driver.context_set)(self.context))
                    .unwrap();
            }
        }

        fn seed_nan_planes(&self) {
            unsafe {
                self.driver
                    .check("cuCtxSetCurrent", (self.driver.context_set)(self.context))
                    .unwrap();
                self.driver
                    .check(
                        "cuMemsetD8_v2",
                        (self.driver.zero)(self.plane_k, PLANE_K_NAN, PLANE_BYTES),
                    )
                    .unwrap();
                self.driver
                    .check(
                        "cuMemsetD8_v2",
                        (self.driver.zero)(self.plane_v, PLANE_V_NAN, PLANE_BYTES),
                    )
                    .unwrap();
                self.driver
                    .check(
                        "cuMemsetD8_v2",
                        (self.driver.zero)(self.captured_k, 0xAA, PLANE_BYTES),
                    )
                    .unwrap();
                self.driver
                    .check(
                        "cuMemsetD8_v2",
                        (self.driver.zero)(self.captured_v, 0xBB, PLANE_BYTES),
                    )
                    .unwrap();
                self.driver
                    .check("cuCtxSynchronize", (self.driver.context_sync)())
                    .unwrap();
            }
        }

        fn download_pair(&self, ptr_k: u64, ptr_v: u64) -> (Vec<u8>, Vec<u8>) {
            let mut k = vec![0u8; PLANE_BYTES];
            let mut v = vec![0u8; PLANE_BYTES];
            unsafe {
                self.driver
                    .check("cuCtxSetCurrent", (self.driver.context_set)(self.context))
                    .unwrap();
                self.driver
                    .check(
                        "cuMemcpyDtoH_v2",
                        (self.driver.download)(k.as_mut_ptr().cast(), ptr_k, PLANE_BYTES),
                    )
                    .unwrap();
                self.driver
                    .check(
                        "cuMemcpyDtoH_v2",
                        (self.driver.download)(v.as_mut_ptr().cast(), ptr_v, PLANE_BYTES),
                    )
                    .unwrap();
            }
            (k, v)
        }

        fn read_planes(&self) -> (Vec<u8>, Vec<u8>) {
            self.download_pair(self.plane_k, self.plane_v)
        }

        fn read_captured(&self) -> (Vec<u8>, Vec<u8>) {
            self.download_pair(self.captured_k, self.captured_v)
        }

        fn release_after_sync(&mut self) {
            if self.context.is_null() {
                return;
            }
            let context = std::mem::replace(&mut self.context, null_mut());
            unsafe {
                self.driver
                    .check("cuCtxSetCurrent", (self.driver.context_set)(context))
                    .expect("cuCtxSetCurrent failed during teardown");
                self.driver
                    .check("cuCtxSynchronize", (self.driver.context_sync)())
                    .expect("cuCtxSynchronize failed during teardown");
                for exec in self.executables.drain(..).rev() {
                    self.driver
                        .check("cuGraphExecDestroy", (self.driver.executable_destroy)(exec))
                        .unwrap();
                }
                for graph in self.templates.drain(..).rev() {
                    self.driver
                        .check("cuGraphDestroy", (self.driver.graph_destroy)(graph))
                        .unwrap();
                }
                for ptr in self.allocations.drain(..).rev() {
                    self.driver
                        .check("cuMemFree_v2", (self.driver.free)(ptr))
                        .unwrap();
                }
                self.driver
                    .check("cuCtxDestroy_v2", (self.driver.context_destroy)(context))
                    .unwrap();
            }
        }
    }

    impl Drop for SyntheticKvRank {
        fn drop(&mut self) {
            if !std::thread::panicking() {
                self.release_after_sync();
            }
        }
    }

    fn assert_plane_bytes(label: &str, k: &[u8], v: &[u8], zero_pages: &[usize]) {
        for page in 0..KV_PAGES {
            let range = page * PAGE_BYTES..(page + 1) * PAGE_BYTES;
            if zero_pages.contains(&page) {
                assert!(
                    k[range.clone()].iter().all(|&b| b == 0x00),
                    "{label}: plane kv_k page {page} must be 0x00"
                );
                assert!(
                    v[range].iter().all(|&b| b == 0x00),
                    "{label}: plane kv_v page {page} must be 0x00"
                );
            } else {
                assert!(
                    k[range.clone()].iter().all(|&b| b == PLANE_K_NAN),
                    "{label}: untouched plane kv_k page {page} must retain 0x7F"
                );
                assert!(
                    v[range].iter().all(|&b| b == PLANE_V_NAN),
                    "{label}: untouched plane kv_v page {page} must retain 0xFF"
                );
            }
        }
    }

    fn poll_local(executor: &mut GraphExecutor) -> FrameCompletion {
        let deadline = Instant::now() + Duration::from_secs(30);
        loop {
            assert!(Instant::now() < deadline, "timed out waiting for Local GPU completion");
            if let Some(done) = executor.poll().unwrap() {
                return done;
            }
            thread::yield_now();
        }
    }

    fn poll_threaded(executor: &mut ThreadedExecutor) -> FrameCompletion {
        let deadline = Instant::now() + Duration::from_secs(30);
        loop {
            assert!(Instant::now() < deadline, "timed out waiting for Threaded GPU completion");
            if let Some(done) = executor.poll().unwrap() {
                return done;
            }
            thread::yield_now();
        }
    }

    fn poll_parallel(executor: &mut TensorParallelExecutor) -> FrameCompletion {
        let deadline = Instant::now() + Duration::from_secs(30);
        loop {
            assert!(Instant::now() < deadline, "timed out waiting for Parallel GPU completion");
            if let Some(done) = executor.poll().unwrap() {
                return done;
            }
            thread::yield_now();
        }
    }

    #[test]
    #[ignore = "requires 2 CUDA devices"]
    fn two_gpu_local_threaded_and_parallel_zero_reclaimed_kv_pages_across_all_planes() {
        let driver = Driver::load().expect("CUDA driver must load");
        let uuids = driver
            .visible_device_uuids()
            .expect("CUDA device enumeration must succeed");
        assert!(
            uuids.len() >= 2,
            "expected at least 2 visible CUDA devices, found {}",
            uuids.len()
        );
        println!("LAYER4_2GPU visible_devices={} uuids={:?}", uuids.len(), uuids);

        let payload = tokens_payload([10, 20, 30, 40]);
        let uploads = [Upload {
            buffer: "tokens",
            offset: 0,
            bytes: &payload,
        }];

        // =====================================================================
        // Phase A: Local GraphExecutor on GPU 0 (in-stream cleared_pages +
        // dedicated zero stream zero_kv_pages + live CUDA poison latching)
        // =====================================================================
        {
            let rank0 = SyntheticKvRank::new(0);
            rank0.seed_nan_planes();
            let mut local = unsafe { GraphExecutor::new(rank0.manifest.clone()).unwrap() };

            // 1. In-stream cleared_pages on resources.model before cuGraphLaunch.
            let cleared = [PageId(5), PageId(3), PageId(2)];
            let f1 = local
                .submit_step(0, &uploads, &cleared, false, false)
                .unwrap()
                .unwrap();
            let c1 = poll_local(&mut local);
            assert_eq!(c1.fence, f1);
            assert!(c1.timing.gpu_ns[0].is_some());
            println!("LAYER4_LOCAL_CLEARED_PAGES fence={} gpu_ns={:?}", f1.0, c1.timing.gpu_ns[0]);

            let (cap_k, cap_v) = rank0.read_captured();
            assert_plane_bytes("local graph-captured", &cap_k, &cap_v, &[2, 3, 5]);
            let (live_k, live_v) = rank0.read_planes();
            assert_plane_bytes("local live-after-submit", &live_k, &live_v, &[2, 3, 5]);

            // 2. Out-of-band zero_kv_pages on resources.zero concurrent with an in-flight frame.
            rank0.seed_nan_planes();
            rank0.bind_context();
            let f2 = local
                .submit_step(0, &uploads, &[PageId(6)], false, false)
                .unwrap()
                .unwrap();
            let t0 = Instant::now();
            local.zero_kv_pages(&[4, 1, 0]).unwrap();
            let zero_us = t0.elapsed().as_micros();
            println!("LAYER4_LOCAL_ZERO_KV_PAGES elapsed_us={zero_us}");
            let c2 = poll_local(&mut local);
            assert_eq!(c2.fence, f2);
            let (live_k, live_v) = rank0.read_planes();
            assert_plane_bytes("local after-zero_kv_pages+inflight", &live_k, &live_v, &[0, 1, 4, 6]);

            rank0.bind_context();
            local.synchronize_idle().unwrap();
            let shutdown = local.close();
            assert!(shutdown.drained && shutdown.error.is_none(), "{shutdown:?}");

            // 3. Live GPU poisoning test: overflow address in plane fails zero_kv_pages and latches poison.
            let mut bad_manifest = rank0.manifest.clone();
            bad_manifest.cache.as_mut().unwrap().planes[0].address = u64::MAX - 16;
            rank0.bind_context();
            let mut poison_exec = unsafe { GraphExecutor::new(bad_manifest).unwrap() };
            let err1 = poison_exec.zero_kv_pages(&[1]).unwrap_err();
            assert!(err1.to_string().contains("overflow"), "{err1}");
            let err2 = poison_exec.zero_kv_pages(&[0]).unwrap_err();
            assert!(
                matches!(err2, Error::Execution(ExecutionError::Poisoned(_))),
                "expected Poisoned after zero_kv_pages failure, got {err2:?}"
            );
            let bad_shutdown = poison_exec.close();
            assert!(bad_shutdown.drained, "{bad_shutdown:?}");
        }

        // =====================================================================
        // Phase B: ThreadedCoordinator across GPU 0 & GPU 1 (real peer_zeros
        // CUDA streams via Stream::with_context + 2-deep pipelined cleared_pages)
        // =====================================================================
        {
            let rank0 = SyntheticKvRank::new(0);
            let rank1 = SyntheticKvRank::new(1);
            rank0.seed_nan_planes();
            rank1.seed_nan_planes();
            rank0.bind_context();
            let mut threaded = unsafe {
                ThreadedExecutor::new(rank0.manifest.clone(), vec![rank1.manifest.clone()]).unwrap()
            };

            // 1. Two-deep pipelined submit_step with cleared_pages across both GPUs.
            let f1 = threaded
                .submit_step(0, &uploads, &[PageId(5), PageId(3), PageId(2)], false, false)
                .unwrap()
                .unwrap();
            let f2 = threaded
                .submit_step(0, &uploads, &[PageId(7)], false, false)
                .unwrap()
                .unwrap();
            let c1 = poll_threaded(&mut threaded);
            let c2 = poll_threaded(&mut threaded);
            assert_eq!((c1.fence, c2.fence), (f1, f2));
            assert!(c1.timing.gpu_ns[..2].iter().all(Option::is_some));
            assert!(c2.timing.gpu_ns[..2].iter().all(Option::is_some));
            println!(
                "LAYER4_THREADED_CLEARED_PAGES f1_gpu_ns={:?} f2_gpu_ns={:?}",
                &c1.timing.gpu_ns[..2],
                &c2.timing.gpu_ns[..2]
            );
            for (rank_idx, rank) in [&rank0, &rank1].into_iter().enumerate() {
                let (cap_k, cap_v) = rank.read_captured();
                assert_plane_bytes(
                    &format!("threaded rank {rank_idx} graph-captured"),
                    &cap_k,
                    &cap_v,
                    &[2, 3, 5, 7],
                );
                let (live_k, live_v) = rank.read_planes();
                assert_plane_bytes(
                    &format!("threaded rank {rank_idx} live"),
                    &live_k,
                    &live_v,
                    &[2, 3, 5, 7],
                );
            }

            // 2. Out-of-band zero_kv_pages via rank 0 resources.zero + rank 1 peer_zeros stream
            // while a frame clearing page 6 is in flight on both GPUs.
            rank0.seed_nan_planes();
            rank1.seed_nan_planes();
            rank0.bind_context();
            let f3 = threaded
                .submit_step(0, &uploads, &[PageId(6)], false, false)
                .unwrap()
                .unwrap();
            let t0 = Instant::now();
            threaded.zero_kv_pages(&[4, 1, 0]).unwrap();
            let zero_us = t0.elapsed().as_micros();
            println!("LAYER4_THREADED_ZERO_KV_PAGES elapsed_us={zero_us}");
            let c3 = poll_threaded(&mut threaded);
            assert_eq!(c3.fence, f3);
            for (rank_idx, rank) in [&rank0, &rank1].into_iter().enumerate() {
                let (live_k, live_v) = rank.read_planes();
                assert_plane_bytes(
                    &format!("threaded rank {rank_idx} after-zero_kv_pages+inflight"),
                    &live_k,
                    &live_v,
                    &[0, 1, 4, 6],
                );
            }

            rank0.bind_context();
            threaded.synchronize_idle().unwrap();
            let shutdown = threaded.close();
            assert!(shutdown.drained && shutdown.error.is_none(), "{shutdown:?}");
        }

        // =====================================================================
        // Phase C: ParallelCoordinator (TensorParallelExecutor + serve_rank)
        // across GPU 0 & GPU 1 over real wire v11 sockets (PREPARE cleared_pages
        // + ZERO_KV_PAGES / ZEROED_KV_PAGES interleaved with in-flight frame)
        // =====================================================================
        {
            let rank0 = SyntheticKvRank::new(0);
            let rank1 = SyntheticKvRank::new(1);
            rank0.seed_nan_planes();
            rank1.seed_nan_planes();
            let (root_stream, peer_stream) = crate::execution::rank_stream::test_pair().unwrap();
            let peer_manifest = rank1.manifest.clone();
            let peer_thread =
                thread::spawn(move || unsafe { serve_rank(peer_manifest, peer_stream, 1, 2) });

            rank0.bind_context();
            let mut parallel = unsafe {
                TensorParallelExecutor::new(rank0.manifest.clone(), vec![root_stream]).unwrap()
            };

            // 1. Wire v11 PREPARE cleared_pages across rank 0 (GPU 0) and rank 1 (GPU 1).
            let f1 = parallel
                .submit(0, &uploads, &[PageId(5), PageId(3), PageId(2)], false)
                .unwrap()
                .unwrap();
            let c1 = poll_parallel(&mut parallel);
            assert_eq!(c1.fence, f1);
            assert!(c1.timing.gpu_ns[..2].iter().all(Option::is_some));
            println!(
                "LAYER4_PARALLEL_V11_CLEARED_PAGES fence={} gpu_ns={:?}",
                f1.0,
                &c1.timing.gpu_ns[..2]
            );
            for (rank_idx, rank) in [&rank0, &rank1].into_iter().enumerate() {
                let (cap_k, cap_v) = rank.read_captured();
                assert_plane_bytes(
                    &format!("parallel rank {rank_idx} graph-captured"),
                    &cap_k,
                    &cap_v,
                    &[2, 3, 5],
                );
                let (live_k, live_v) = rank.read_planes();
                assert_plane_bytes(
                    &format!("parallel rank {rank_idx} live"),
                    &live_k,
                    &live_v,
                    &[2, 3, 5],
                );
            }

            // 2. Wire v11 ZERO_KV_PAGES / ZEROED_KV_PAGES interleaved with an in-flight frame.
            rank0.seed_nan_planes();
            rank1.seed_nan_planes();
            rank0.bind_context();
            let f2 = parallel
                .submit(0, &uploads, &[PageId(6)], false)
                .unwrap()
                .unwrap();
            let t0 = Instant::now();
            parallel.zero_kv_pages(&[4, 1, 0]).unwrap();
            let zero_us = t0.elapsed().as_micros();
            println!("LAYER4_PARALLEL_V11_ZERO_KV_PAGES elapsed_us={zero_us}");
            let c2 = poll_parallel(&mut parallel);
            assert_eq!(c2.fence, f2);
            assert!(c2.timing.gpu_ns[..2].iter().all(Option::is_some));
            for (rank_idx, rank) in [&rank0, &rank1].into_iter().enumerate() {
                let (live_k, live_v) = rank.read_planes();
                assert_plane_bytes(
                    &format!("parallel rank {rank_idx} after-zero_kv_pages+inflight"),
                    &live_k,
                    &live_v,
                    &[0, 1, 4, 6],
                );
            }

            rank0.bind_context();
            parallel.synchronize_idle().unwrap();
            let root_shutdown = parallel.close();
            let peer_shutdown = peer_thread.join().unwrap();
            assert!(
                root_shutdown.drained && root_shutdown.error.is_none(),
                "root parallel shutdown failed: {root_shutdown:?}"
            );
            assert!(
                peer_shutdown.drained && peer_shutdown.error.is_none(),
                "peer parallel shutdown failed: {peer_shutdown:?}"
            );
            println!("LAYER4_2GPU_ALL_EXECUTORS_PASSED 0_CUDA_ERRORS");
        }
    }
}
