/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use super::*;
use crate::{ReplayWorker, cuda::Stream};
use std::{
    sync::atomic::{AtomicU32, Ordering},
    time::Duration,
};

#[test]
#[ignore = "requires FLARE_EVENT_TEST_CORE exported by fixed_core_fixture.py on the assigned GPU"]
fn named_external_wait_survives_export_and_native_replay() {
    let root = std::path::PathBuf::from(std::env::var_os("FLARE_EVENT_TEST_CORE").unwrap());
    let owner =
        unsafe { NativeResources::load(test_support::authorize(root.join("core")), 0).unwrap() };
    let stream = Stream::open(owner.context as usize, 0).unwrap();
    let flag = stream.mapped_host_buffer(4).unwrap();
    let address = stream.mapped_address(&flag).unwrap();
    let ready = unsafe { &*(flag.address() as *const AtomicU32) };
    let worker = unsafe { ReplayWorker::new(owner.graph_bundle(), 1).unwrap() };
    let expected: serde_json::Value =
        serde_json::from_slice(&std::fs::read(root.join("expected.json")).unwrap()).unwrap();
    let manifest = owner.execution_manifest().unwrap();
    manifest.validate().unwrap();
    assert_eq!(manifest.completion_token_capacity, expected["completion_token_capacity"].as_u64().unwrap() as usize);
    assert_eq!(manifest.buffer("completion_records").unwrap().shape[2], 16 + manifest.completion_token_capacity);
    for generation in 1..=3 {
        unsafe {
            stream.wait_value(address, generation).unwrap();
            stream
                .record_borrowed(owner.events["input_ready"] as usize)
                .unwrap();
        }
        worker.submit(0, 1).unwrap();
        let early = worker.poll(Duration::from_millis(20));
        ready.store(generation, Ordering::Release);
        assert!(early.unwrap().is_none());
        let result = worker.poll(Duration::from_secs(10)).unwrap().unwrap();
        assert!(result.error.is_none(), "{:?}", result.error);
        let output = owner
            .download(expected["reference"]["allocation"].as_str().unwrap())
            .unwrap();
        let offset = expected["reference"]["offset"].as_u64().unwrap() as usize;
        let values: Vec<u8> = serde_json::from_value(expected["bytes"].clone()).unwrap();
        assert_eq!(&output[offset..offset + values.len()], values);
    }
    assert!(worker.close().drained);
    stream.synchronize().unwrap();
}

#[test]
#[ignore = "requires FLARE_ENGRAM_TEST_CORE exported by engram_core_fixture.py on the assigned GPU"]
fn disk_cached_and_resident_tables_feed_native_b12x_graphs() {
    use super::{payload::Files, protection::AuthorizedKind};
    use crate::{
        engram::{Binding, Shared, Storage},
        execution::{GraphExecutor, Upload},
    };
    let root = std::path::PathBuf::from(std::env::var_os("FLARE_ENGRAM_TEST_CORE").unwrap());
    let table_rank: usize = std::env::var("FLARE_ENGRAM_TEST_RANK")
        .map(|rank| rank.parse().unwrap())
        .unwrap_or(0);
    let reference_rows: Vec<usize> =
        serde_json::from_slice(&std::fs::read(root.join("reference_rows.json")).unwrap()).unwrap();
    // Keep disk-cached cases below the compact fixture's table size (~310-990 KiB across
    // `table_world` 1..=2) so row caching and read-failure paths stay on disk, while also
    // exercising whole-table promotion under `Storage::Disk` when the budget fits the table.
    for (storage, cache_bytes, expect_cached, fail_read, resident_scales) in [
        (Storage::Disk, 0, false, false, false),
        (Storage::Ram, 0, false, false, false),
        (Storage::Disk, 128 << 10, true, false, false),
        (Storage::Disk, 2 << 20, false, false, false),
        (Storage::Disk, 0, false, true, false),
        (Storage::Disk, 128 << 10, true, true, false),
        (Storage::Disk, 0, false, false, true),
        (Storage::Disk, 128 << 10, true, false, true),
        (Storage::Disk, 128 << 10, true, true, true),
    ] {
        let authorized = test_support::authorize(root.join("core"));
        let AuthorizedKind::Payload(payload) = authorized.kind else {
            panic!("Engram fixture must use a payload core");
        };
        let index = payload.loaded_descriptor().unwrap();
        let (archive, mut cores) = payload.into_parts();
        let core = cores.remove(0);
        core.validate().unwrap();
        archive.validate(&core).unwrap();
        let catalog = index.engram.unwrap();
        let layout = &catalog.tables[0];
        assert_eq!(reference_rows.len(), layout.rows as usize);
        let weight_source = archive
            .asset_path(layout.weights.as_ref().unwrap())
            .unwrap();
        let (first_row, rows, world) = if layout.shards.is_empty() {
            (0, layout.rows, 1)
        } else {
            let rank_shards: Vec<_> = layout
                .shards
                .iter()
                .filter(|shard| shard.rank as usize == table_rank)
                .collect();
            let first_row = rank_shards[0].first_row;
            let rows: u64 = rank_shards.iter().map(|shard| shard.rows).sum();
            let world = layout.shards.last().unwrap().rank as usize + 1;
            (first_row, rows, world)
        };
        let tables = super::engram::decode(catalog, &archive, &core, table_rank, world).unwrap();
        let progress = StartupProgress::silent();
        let phase = progress.phase("Load test model", None);
        let mut owner = unsafe { NativeResources::initialize(&core, 0).unwrap() };
        unsafe {
            owner.reserve(&core).unwrap();
            owner.allocate(&core, &phase).unwrap();
            owner.load_payload(&archive, &core, &phase, 1).unwrap();
            owner
                .prepare_kernels(&archive, &core, &phase, None, false)
                .unwrap();
            owner.prepare_graphs(&archive, &core, &phase).unwrap();
        }
        let failed_source = std::env::temp_dir().join(format!(
            "helios-engram-truncated-{}.safetensors",
            std::process::id()
        ));
        let mut sources = archive
            .direct_files()
            .collect::<crate::Result<Vec<_>>>()
            .unwrap();
        if fail_read {
            let file = tables.tables[0].planes.weights.segments[0].file;
            std::fs::copy(&weight_source, &failed_source).unwrap();
            // Corrupt the private copy; snapshot payloads themselves remain read-only.
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                std::fs::set_permissions(&failed_source, std::fs::Permissions::from_mode(0o600))
                    .unwrap();
            }
            #[cfg(windows)]
            {
                let mut permissions = std::fs::metadata(&failed_source).unwrap().permissions();
                permissions.set_readonly(false);
                std::fs::set_permissions(&failed_source, permissions).unwrap();
            }
            sources[file] =
                std::sync::Arc::new(crate::os::direct_file(&failed_source, false).unwrap());
        }
        let shared = Shared::new(
            tables,
            &sources,
            1,
            4,
            owner.context as usize,
            0,
            storage,
            cache_bytes,
            1,
            resident_scales,
            true,
            crate::os::ThpAdvice::Default,
            None,
        )
        .unwrap();
        assert!(shared.cache_bytes() <= cache_bytes);
        if expect_cached {
            assert!(
                shared.cache_bytes() > 0,
                "expected disk row cache for budget {cache_bytes}"
            );
        } else {
            assert_eq!(
                shared.cache_bytes(),
                0,
                "expected zero row cache for {storage:?} budget {cache_bytes}"
            );
        }
        let mut manifest = owner.execution_manifest().unwrap();
        let output = manifest.buffer("output").unwrap().clone();
        manifest.engram = Some(Binding {
            shared,
            rank: 0,
            events: vec![owner.events["engram_1_ready"] as usize],
            in_graph: None,
        });
        let stream = Stream::open(manifest.context, 0).unwrap();
        let mut downloaded = stream.host_buffer(output.nbytes).unwrap();
        let transfer = vec![0x5a; manifest.buffer("transfer_source").unwrap().nbytes];
        let mut executor = unsafe { GraphExecutor::new(manifest).unwrap() };
        if fail_read {
            std::fs::OpenOptions::new()
                .write(true)
                .open(&failed_source)
                .unwrap()
                .set_len(0)
                .unwrap();
            let bytes = vec![0; 96 * 8];
            executor
                .submit(
                    0,
                    &[
                        Upload {
                            buffer: "engram_1_hashes",
                            offset: 0,
                            bytes: &bytes,
                        },
                        Upload {
                            buffer: "transfer_source",
                            offset: 0,
                            bytes: &transfer,
                        },
                    ],
                    false,
                )
                .unwrap()
                .unwrap();
            // A second reader job may already be queued when the first disk read fails.
            // Either preflight observes that error or both queued frames drain explicitly.
            match executor.submit(
                0,
                &[
                    Upload {
                        buffer: "engram_1_hashes",
                        offset: 0,
                        bytes: &bytes,
                    },
                    Upload {
                        buffer: "transfer_source",
                        offset: 0,
                        bytes: &transfer,
                    },
                ],
                false,
            ) {
                Ok(Some(_)) => {}
                Ok(None) => panic!("second Engram frame was unavailable"),
                Err(error) => assert!(error.to_string().contains("Engram read")),
            }
            let deadline = std::time::Instant::now() + Duration::from_secs(10);
            loop {
                match executor.poll() {
                    Err(error) => {
                        assert!(error.to_string().contains("Engram read"));
                        break;
                    }
                    Ok(Some(_)) => panic!("failed table read delivered a completion"),
                    Ok(None) => {}
                }
                assert!(std::time::Instant::now() < deadline);
                std::thread::yield_now();
            }
            let shutdown = executor.close();
            assert!(shutdown.drained && shutdown.error.is_some());
            std::fs::remove_file(failed_source).unwrap();
            continue;
        }
        // Distinct requests exercise both pinned frames before either completion is retired.
        for generations in [[1, 2], [2, 3], [3, 1]] {
            let mut pending = Vec::new();
            for generation in generations {
                let ids: Vec<i64> = (0..96)
                    .map(|row| {
                        if generation == 3 && row >= 48 {
                            -1
                        } else {
                            (row * 19 + generation) % rows as i64
                        }
                    })
                    .collect();
                let checksum: i64 = ids
                    .iter()
                    .filter(|id| **id >= 0)
                    .map(|id| {
                        let source_row = reference_rows[first_row as usize + *id as usize];
                        (0..256)
                            .map(|column| {
                                let value = ((source_row * 256 + column) % 15) as i64 - 7;
                                value * value
                            })
                            .sum::<i64>()
                    })
                    .sum();
                let bytes: Vec<u8> = ids.iter().flat_map(|n| n.to_le_bytes()).collect();
                let fence = executor
                    .submit(
                        0,
                        &[
                            Upload {
                                buffer: "engram_1_hashes",
                                offset: 0,
                                bytes: &bytes,
                            },
                            Upload {
                                buffer: "transfer_source",
                                offset: 0,
                                bytes: &transfer,
                            },
                        ],
                        false,
                    )
                    .unwrap()
                    .unwrap();
                pending.push((fence, checksum, ids));
            }
            let deadline = std::time::Instant::now() + Duration::from_secs(10);
            for (fence, checksum, _) in &pending {
                loop {
                    if let Some(completion) = executor.poll().unwrap() {
                        assert_eq!(completion.fence, *fence);
                        assert_eq!(
                            completion.records[0].consumed_tokens, *checksum,
                            "{storage:?}: captured row checksum for {fence:?}"
                        );
                        break;
                    }
                    assert!(std::time::Instant::now() < deadline);
                    std::thread::yield_now();
                }
            }
            let generation = generations[1];
            let ids = &pending[1].2;
            unsafe {
                stream
                    .download(&downloaded, output.address, output.nbytes)
                    .unwrap();
            }
            stream.synchronize().unwrap();
            for (row, id) in ids.iter().enumerate() {
                for column in 0..256 {
                    let value = if *id < 0 {
                        0.0
                    } else {
                        let source_row = reference_rows[first_row as usize + *id as usize];
                        ((source_row * 256 + column) % 15) as f32 - 7.0
                    };
                    let expected = (value.to_bits() >> 16) as u16;
                    let offset = (row * 256 + column) * 2;
                    let actual = u16::from_le_bytes(
                        downloaded.bytes()[offset..offset + 2].try_into().unwrap(),
                    );
                    assert_eq!(
                        actual, expected,
                        "{storage:?}: generation {generation}, row {row}, column {column}"
                    );
                }
            }
            downloaded.bytes_mut().fill(0xA5);
        }
        assert!(executor.close().drained);
    }
}

#[test]
fn in_graph_engram_delivery_lowers_event_wait_and_streams_without_queue_deadlock() {
    use std::collections::HashMap;
    use std::ptr::null_mut;

    if std::env::var_os("FLARE_RUN_CUDA_TESTS").as_deref() != Some(std::ffi::OsStr::new("1")) {
        return;
    }

    let driver = Driver::load().expect("load CUDA driver");
    let mut device = 0;
    let mut ctx: Handle = null_mut();
    unsafe {
        driver.check("cuInit", (driver.init)(0)).unwrap();
        driver
            .check("cuDeviceGet", (driver.device)(&mut device, 0))
            .unwrap();
        driver
            .check("cuCtxCreate_v2", (driver.context_create)(&mut ctx, 0, device))
            .unwrap();
    }

    let alloc_mapped = |nbytes: usize| -> (Handle, u64) {
        let mut host = null_mut();
        let mut dev = 0u64;
        unsafe {
            driver
                .check("cuMemHostAlloc", (driver.host_allocate)(&mut host, nbytes, 3))
                .unwrap();
            std::ptr::write_bytes(host.cast::<u8>(), 0, nbytes);
            driver
                .check(
                    "cuMemHostGetDevicePointer_v2",
                    (driver.host_device)(&mut dev, host, 0),
                )
                .unwrap();
        }
        (host, dev)
    };
    let alloc_dev = |nbytes: usize| -> u64 {
        let mut dev = 0u64;
        unsafe {
            driver
                .check("cuMemAlloc_v2", (driver.allocate)(&mut dev, nbytes))
                .unwrap();
        }
        dev
    };

    const TOKENS: usize = 8;
    const HEADS: usize = 4;
    const W_ROW_BYTES: usize = 64;
    const S_ROW_BYTES: usize = 16;
    const W_BYTES: usize = TOKENS * HEADS * W_ROW_BYTES;
    const S_BYTES: usize = TOKENS * HEADS * S_ROW_BYTES;

    let (ready_h, ready_d) = alloc_mapped(8);
    let (free_h, free_d) = alloc_mapped(8);
    let (mbox_h, mbox_d) = alloc_mapped(8);
    let (stage_w0_h, _) = alloc_mapped(W_BYTES);
    let (stage_s0_h, _) = alloc_mapped(S_BYTES);
    let (stage_w1_h, _) = alloc_mapped(W_BYTES);
    let (stage_s1_h, _) = alloc_mapped(S_BYTES);
    let (check_w0_h, check_w0_d) = alloc_mapped(W_BYTES);
    let (check_s0_h, check_s0_d) = alloc_mapped(S_BYTES);
    let (check_w1_h, check_w1_d) = alloc_mapped(W_BYTES);
    let (check_s1_h, check_s1_d) = alloc_mapped(S_BYTES);
    let dev_w0 = alloc_dev(W_BYTES);
    let dev_s0 = alloc_dev(S_BYTES);
    let dev_w1 = alloc_dev(W_BYTES);
    let dev_s1 = alloc_dev(S_BYTES);

    let mut delivery = HashMap::new();
    delivery.insert(
        "engram_1_ready".to_string(),
        InGraphEngramSpec {
            ready_word_host: ready_h as usize,
            ready_word_gpu: ready_d,
            heads: HEADS,
            weights_alloc: "w0".to_string(),
            weights_offset: 0,
            weights_row_bytes: W_ROW_BYTES,
            weights_stage: Some((stage_w0_h as usize, W_BYTES)),
            scales_alloc: Some(("s0".to_string(), 0)),
            scales_row_bytes: S_ROW_BYTES,
            scales_stage: Some((stage_s0_h as usize, S_BYTES)),
        },
    );
    delivery.insert(
        "engram_14_ready".to_string(),
        InGraphEngramSpec {
            ready_word_host: ready_h as usize + 4,
            ready_word_gpu: ready_d + 4,
            heads: HEADS,
            weights_alloc: "w1".to_string(),
            weights_offset: 0,
            weights_row_bytes: W_ROW_BYTES,
            weights_stage: Some((stage_w1_h as usize, W_BYTES)),
            scales_alloc: Some(("s1".to_string(), 0)),
            scales_row_bytes: S_ROW_BYTES,
            scales_stage: Some((stage_s1_h as usize, S_BYTES)),
        },
    );

    let mut allocs: HashMap<&str, ResolvedAllocation> = HashMap::new();
    allocs.insert("w0", ResolvedAllocation { address: dev_w0, nbytes: W_BYTES, memory: Memory::Device });
    allocs.insert("s0", ResolvedAllocation { address: dev_s0, nbytes: S_BYTES, memory: Memory::Device });
    allocs.insert("w1", ResolvedAllocation { address: dev_w1, nbytes: W_BYTES, memory: Memory::Device });
    allocs.insert("s1", ResolvedAllocation { address: dev_s1, nbytes: S_BYTES, memory: Memory::Device });
    allocs.insert("cw0", ResolvedAllocation { address: check_w0_d, nbytes: W_BYTES, memory: Memory::MappedHost });
    allocs.insert("cs0", ResolvedAllocation { address: check_s0_d, nbytes: S_BYTES, memory: Memory::MappedHost });
    allocs.insert("cw1", ResolvedAllocation { address: check_w1_d, nbytes: W_BYTES, memory: Memory::MappedHost });
    allocs.insert("cs1", ResolvedAllocation { address: check_s1_d, nbytes: S_BYTES, memory: Memory::MappedHost });
    allocs.insert("mbox", ResolvedAllocation { address: mbox_d, nbytes: 8, memory: Memory::MappedHost });

    // Graph nodes simulate deferred split-publish:
    // 0: EventWait(engram_1_ready) -> lowered to WAIT32 + H2D(w0, s0) + join
    // 1: Copy(w0 -> cw0)
    // 2: Copy(s0 -> cs0)
    // 3: BatchMemOp(Write32 mbox[1] = 1) (deferred publish of table 1 AFTER table 0!)
    // 4: EventWait(engram_14_ready) -> lowered to WAIT32 + H2D(w1, s1) + join
    // 5: Copy(w1 -> cw1)
    // 6: Copy(s1 -> cs1)
    let nodes_spec = vec![
        Node::EventWait { event: "engram_1_ready".to_string() },
        Node::Copy {
            source: Reference { allocation: "w0".to_string(), offset: 0 },
            destination: Reference { allocation: "cw0".to_string(), offset: 0 },
            nbytes: W_BYTES,
        },
        Node::Copy {
            source: Reference { allocation: "s0".to_string(), offset: 0 },
            destination: Reference { allocation: "cs0".to_string(), offset: 0 },
            nbytes: S_BYTES,
        },
        Node::BatchMemOp {
            ops: vec![BatchMemOpKind::Write32 {
                address: Reference { allocation: "mbox".to_string(), offset: 4 },
                value: 1,
                flags: 0,
            }],
            flags: 0,
        },
        Node::EventWait { event: "engram_14_ready".to_string() },
        Node::Copy {
            source: Reference { allocation: "w1".to_string(), offset: 0 },
            destination: Reference { allocation: "cw1".to_string(), offset: 0 },
            nbytes: W_BYTES,
        },
        Node::Copy {
            source: Reference { allocation: "s1".to_string(), offset: 0 },
            destination: Reference { allocation: "cs1".to_string(), offset: 0 },
            nbytes: S_BYTES,
        },
    ];
    let raw_edges = vec![
        format::Edge { source: 0, destination: 1, data: [0; 8] },
        format::Edge { source: 0, destination: 2, data: [0; 8] },
        format::Edge { source: 1, destination: 3, data: [0; 8] },
        format::Edge { source: 2, destination: 3, data: [0; 8] },
        format::Edge { source: 3, destination: 4, data: [0; 8] },
        format::Edge { source: 4, destination: 5, data: [0; 8] },
        format::Edge { source: 4, destination: 6, data: [0; 8] },
    ];

    let mut graph_handle: Handle = null_mut();
    let mut exec_handle: Handle = null_mut();
    let empty_funcs = HashMap::new();
    let empty_syms = HashMap::new();
    let build_ctx = GraphNodeBuildContext {
        driver: &driver,
        rank: 0,
        graph_index: 0,
        graph_name: "engram_in_graph_test",
        graph_context: ctx,
        upload_stream: null_mut(),
        avail_sms: 1,
        partition_sms: None,
        partition_cluster: None,
        scope: "device",
        effective_hint: "",
        functions: &empty_funcs,
        function_symbols: &empty_syms,
        events: None,
        engram_delivery: Some(&delivery),
        engram_tokens: Some(TOKENS),
        host_vmm: false,
    };

    unsafe {
        driver
            .check("cuGraphCreate", (driver.graph_create)(&mut graph_handle, 0))
            .unwrap();
        // Fail-closed lowering checks: non-consuming graphs (`engram_tokens: None`), zero-token
        // graphs (`Some(0)`), and device-staged planes resolving to zero copy bytes must all error.
        let mut scratch_graph: Handle = null_mut();
        driver
            .check("cuGraphCreate", (driver.graph_create)(&mut scratch_graph, 0))
            .unwrap();
        let mut scratch_dyn = HashMap::new();
        let mut scratch_cluster = 0u32;
        let mut scratch_cache = HashMap::new();
        let mut scratch_edges = Vec::new();
        let lookup_alloc = |name: &str| {
            allocs
                .get(name)
                .copied()
                .ok_or_else(|| invalid(format!("missing {name}")))
        };
        let mut non_consuming_ctx = build_ctx;
        non_consuming_ctx.engram_tokens = None;
        assert!(
            add_graph_node_with_expansion(
                &non_consuming_ctx,
                scratch_graph,
                0,
                &Node::EventWait {
                    event: "engram_1_ready".to_string(),
                },
                &mut scratch_dyn,
                &mut scratch_cluster,
                &mut scratch_cache,
                &mut scratch_edges,
                &lookup_alloc,
            )
            .is_err()
        );
        let mut zero_token_ctx = build_ctx;
        zero_token_ctx.engram_tokens = Some(0);
        assert!(
            add_graph_node_with_expansion(
                &zero_token_ctx,
                scratch_graph,
                0,
                &Node::EventWait {
                    event: "engram_1_ready".to_string(),
                },
                &mut scratch_dyn,
                &mut scratch_cluster,
                &mut scratch_cache,
                &mut scratch_edges,
                &lookup_alloc,
            )
            .is_err()
        );
        let mut zero_row_delivery = delivery.clone();
        zero_row_delivery.get_mut("engram_1_ready").unwrap().weights_row_bytes = 0;
        let mut zero_row_ctx = build_ctx;
        zero_row_ctx.engram_delivery = Some(&zero_row_delivery);
        assert!(
            add_graph_node_with_expansion(
                &zero_row_ctx,
                scratch_graph,
                0,
                &Node::EventWait {
                    event: "engram_1_ready".to_string(),
                },
                &mut scratch_dyn,
                &mut scratch_cluster,
                &mut scratch_cache,
                &mut scratch_edges,
                &lookup_alloc,
            )
            .is_err()
        );
        let _ = (driver.graph_destroy)(scratch_graph);

        let mut entries = Vec::with_capacity(nodes_spec.len());
        let mut exits = Vec::with_capacity(nodes_spec.len());
        let mut extra_edges = Vec::new();
        let mut dyn_shared = HashMap::new();
        let mut max_cluster = 0u32;
        let mut cluster_cache = HashMap::new();
        for (idx, node) in nodes_spec.iter().enumerate() {
            let (entry, exit) = add_graph_node_with_expansion(
                &build_ctx,
                graph_handle,
                idx,
                node,
                &mut dyn_shared,
                &mut max_cluster,
                &mut cluster_cache,
                &mut extra_edges,
                &|name| Ok(allocs[name]),
            )
            .unwrap();
            entries.push(entry);
            exits.push(exit);
        }
        // Each lowered EventWait with weights+scales adds 4 internal edges (wait->w, wait->s, w->join, s->join).
        assert_eq!(extra_edges.len(), 8);
        let mut edge_iter = raw_edges.into_iter();
        let mut declared = add_graph_edges_from_split(
            &driver,
            graph_handle,
            nodes_spec.len(),
            7,
            &entries,
            &exits,
            || Ok(edge_iter.next().unwrap()),
        )
        .unwrap();
        declared.extend_from_slice(&extra_edges);
        let mut retained = 0usize;
        driver
            .check(
                "cuGraphGetEdges_v2",
                (driver.graph_get_edges)(graph_handle, null_mut(), null_mut(), null_mut(), &mut retained),
            )
            .unwrap();
        assert_eq!(retained, declared.len());
        driver
            .check(
                "cuGraphInstantiateWithFlags",
                (driver.graph_instantiate)(&mut exec_handle, graph_handle, 0x9),
            )
            .unwrap();
    }

    let model_stream = Stream::open(ctx as usize, device).unwrap();
    let ev_done = [model_stream.event().unwrap(), model_stream.event().unwrap()];
    let ready0 = ready_h as usize;
    let ready1 = ready_h as usize + 4;
    let free0 = free_h as usize;
    let free1 = free_h as usize + 4;
    let mbox0 = mbox_h as usize;
    let mbox1 = mbox_h as usize + 4;
    let sw0 = stage_w0_h as usize;
    let ss0 = stage_s0_h as usize;
    let sw1 = stage_w1_h as usize;
    let ss1 = stage_s1_h as usize;

    // Two CPU worker threads with zero CUDA calls deliver tables 0 and 1 across 12 pipelined steps.
    let w0_thread = std::thread::spawn(move || {
        for step in 1u32..=12 {
            let f = unsafe { &*(free0 as *const AtomicU32) };
            let m = unsafe { &*(mbox0 as *const AtomicU32) };
            while m.load(Ordering::Acquire) < step || f.load(Ordering::Acquire) < step {
                std::hint::spin_loop();
            }
            unsafe {
                std::ptr::write_bytes(sw0 as *mut u8, (step as u8).wrapping_add(0x10), W_BYTES);
                std::ptr::write_bytes(ss0 as *mut u8, (step as u8).wrapping_add(0x20), S_BYTES);
                (&*(ready0 as *const AtomicU32)).store(1, Ordering::Release);
            }
        }
    });
    let w1_thread = std::thread::spawn(move || {
        for step in 1u32..=12 {
            let f = unsafe { &*(free1 as *const AtomicU32) };
            let m = unsafe { &*(mbox1 as *const AtomicU32) };
            while m.load(Ordering::Acquire) == 0 || f.load(Ordering::Acquire) < step {
                std::hint::spin_loop();
            }
            m.store(0, Ordering::Release);
            unsafe {
                std::ptr::write_bytes(sw1 as *mut u8, (step as u8).wrapping_add(0x30), W_BYTES);
                std::ptr::write_bytes(ss1 as *mut u8, (step as u8).wrapping_add(0x40), S_BYTES);
                (&*(ready1 as *const AtomicU32)).store(1, Ordering::Release);
            }
        }
    });

    for step in 1u32..=12 {
        let frame = (step as usize) % 2;
        if step > 2 {
            ev_done[frame].synchronize().unwrap();
        }
        unsafe {
            model_stream.write_value(free_d as usize, step).unwrap();
            model_stream.write_value((free_d + 4) as usize, step).unwrap();
            model_stream.write_value(mbox_d as usize, step).unwrap();
            model_stream.launch(exec_handle as usize).unwrap();
            model_stream.write_value(ready_d as usize, 0).unwrap();
            model_stream.write_value((ready_d + 4) as usize, 0).unwrap();
        }
        model_stream.record(&ev_done[frame]).unwrap();
    }
    model_stream.synchronize().unwrap();
    w0_thread.join().unwrap();
    w1_thread.join().unwrap();

    unsafe {
        let cw0 = std::slice::from_raw_parts(check_w0_h.cast::<u8>(), W_BYTES);
        let cs0 = std::slice::from_raw_parts(check_s0_h.cast::<u8>(), S_BYTES);
        let cw1 = std::slice::from_raw_parts(check_w1_h.cast::<u8>(), W_BYTES);
        let cs1 = std::slice::from_raw_parts(check_s1_h.cast::<u8>(), S_BYTES);
        assert!(cw0.iter().all(|&b| b == 12u8.wrapping_add(0x10)));
        assert!(cs0.iter().all(|&b| b == 12u8.wrapping_add(0x20)));
        assert!(cw1.iter().all(|&b| b == 12u8.wrapping_add(0x30)));
        assert!(cs1.iter().all(|&b| b == 12u8.wrapping_add(0x40)));

        drop(ev_done);
        drop(model_stream);
        let _ = (driver.executable_destroy)(exec_handle);
        let _ = (driver.graph_destroy)(graph_handle);
        for d in [dev_w0, dev_s0, dev_w1, dev_s1] {
            let _ = (driver.free)(d);
        }
        for h in [
            ready_h, free_h, mbox_h, stage_w0_h, stage_s0_h, stage_w1_h, stage_s1_h,
            check_w0_h, check_s0_h, check_w1_h, check_s1_h,
        ] {
            let _ = (driver.host_free)(h);
        }
        let _ = (driver.context_destroy)(ctx);
    }
}
