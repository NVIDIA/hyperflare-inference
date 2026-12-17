/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Live two-GPU CUDA qualification tests for local multi-rank cores declaring a rank-0
//! persistent worker alongside plain peer ranks, VMM `Memory::Peer` mappings, cross-GPU
//! cooperative collectives, VMM sleep/wake barriers, and startup-failure / abandonment paths.

use std::path::Path;
use std::process::Command;
use std::sync::Arc;
use std::time::{Duration, Instant};

use prost::Message;
use ring::signature::{Ed25519KeyPair, KeyPair};

use crate::core::{PayloadId, container, export, schema::wire as core_wire};
use crate::execution::{RankExecutor, RankPeers, SleepLevel, WorkerState};
use crate::runtime_core::driver::Driver;
use crate::runtime_core::format::CU_LAUNCH_ATTRIBUTE_COOPERATIVE;
use crate::runtime_core::protobuf::wire as rt_wire;
use crate::runtime_core::{LoadOptions, NativeModel, Publisher, StartupProgress, VerifiedCore};

const PEER_TUNING_DONE: u32 = 0x51A4_7E11;
const SLAB_BYTES: u64 = 2 << 20;
const STATE_UNIT_BYTES: u64 = 2 << 20;
const STATE_ROWS: u64 = 2;

const TEST_CU_SOURCE: &str = r#"
#include <cooperative_groups.h>

extern "C" __global__ void worker_spin(
    const unsigned int* stop_flag,
    unsigned long long* metrics,
    const unsigned int* peer_ready_word
) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        unsigned long long iters = 0;
        asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(iters) : "l"(metrics) : "memory");
        // Clear exit sentinel on launch / post-wake restart.
        asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(metrics + 1), "l"(0ULL) : "memory");
        // Snapshot peer's startup-tuning sentinel on the very first instruction of worker launch.
        unsigned int first_peer = 0;
        asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(first_peer) : "l"(peer_ready_word) : "memory");
        asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(metrics + 2), "l"((unsigned long long)first_peer) : "memory");

        while (true) {
            unsigned int stop = 0;
            asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(stop) : "l"(stop_flag) : "memory");
            if (stop != 0u) break;

            unsigned int peer_val = 0;
            asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(peer_val) : "l"(peer_ready_word) : "memory");
            if (peer_val != 0x51A47E11u) {
                unsigned long long errs = 0;
                asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(errs) : "l"(metrics + 3) : "memory");
                ++errs;
                asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(metrics + 3), "l"(errs) : "memory");
            }

            ++iters;
            asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(metrics), "l"(iters) : "memory");
            asm volatile("nanosleep.u32 2000;");
        }
        asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(metrics + 1), "l"(1ULL) : "memory");
    }
}

extern "C" __global__ void rank0_startup_tune(
    const unsigned long long* metrics,
    unsigned int* local_ready,
    int* tuned_val,
    int* status
) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        unsigned long long m = 0;
        asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(m) : "l"(metrics) : "memory");
        asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(local_ready), "r"(0x51A47E11u) : "memory");
        *tuned_val = 10;
        *status = (m == 0ULL) ? 0 : 1;
    }
}

extern "C" __global__ void rank1_startup_tune(
    unsigned int* local_ready,
    int* tuned_val,
    int* status,
    int fail_flag
) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        // Hold peer startup open briefly so an unordered rank-0 persistent worker launch would
        // observe `local_ready == 0` across Memory::Peer.
        for (int i = 0; i < 8000; ++i) {
            asm volatile("nanosleep.u32 1000;");
        }
        asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(local_ready), "r"(0x51A47E11u) : "memory");
        *tuned_val = 20;
        *status = fail_flag;
    }
}

extern "C" __global__ void collective_decode_step(
    const int* frame_index,
    const long long* submission_seq,
    const int* tuned_val,
    unsigned int* local_peer_buf,
    unsigned int* remote_peer_buf,
    long long* completion_records,
    int mismatch_offset
) {
    cooperative_groups::grid_group grid = cooperative_groups::this_grid();
    grid.sync();

    if (blockIdx.x == 0 && threadIdx.x == 0) {
        const int frame = frame_index[0];
        const long long seq = submission_seq[0];
        const unsigned int epoch = static_cast<unsigned int>(seq);
        const unsigned int my_val = static_cast<unsigned int>(*tuned_val) + epoch;

        // Publish local contribution and epoch, then wait for peer across Memory::Peer.
        asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(local_peer_buf + 1), "r"(my_val) : "memory");
        asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(local_peer_buf + 2), "r"(epoch) : "memory");

        unsigned int peer_epoch = 0;
        while (peer_epoch != epoch) {
            asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(peer_epoch) : "l"(remote_peer_buf + 2) : "memory");
        }
        unsigned int peer_val = 0;
        asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(peer_val) : "l"(remote_peer_buf + 1) : "memory");

        // Two-way ack barrier so neither rank overwrites its send slot before the peer reads it.
        asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(local_peer_buf + 3), "r"(epoch) : "memory");
        unsigned int peer_ack = 0;
        while (peer_ack != epoch) {
            asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(peer_ack) : "l"(remote_peer_buf + 3) : "memory");
        }

        const long long reduced = static_cast<long long>(my_val + peer_val);
        // Completion record stride for completion_token_capacity=8 is 24 i64 words per row.
        long long* row = completion_records + frame * 24;
        row[0] = 1; // generation
        // A nonzero `mismatch_offset` injects a peer-rank completion sequence mismatch so rank 1
        // fails post-launch completion validation, poisoning ThreadedExecutor into `abandon()`.
        row[1] = (mismatch_offset != 0) ? (seq + 999) : seq; // submission_sequence
        row[2] = 1;       // consumed_tokens
        row[3] = 1;       // generated_tokens
        row[4] = reduced; // token_id
        row[5] = 1;       // status = active
        row[6] = 0;       // error_code
        row[7] = 0;       // reserved
        row[8] = 1;       // emitted_count
        row[9] = 0;       // offered_drafts
        row[10] = 0;      // accepted_drafts
        row[11] = 0;      // copy_offered_mask
        row[12] = 0;      // model_reserved
        row[13] = 0;      // draft_cache_consumed
        row[14] = 0;
        row[15] = 1;      // verification_width
        row[16] = reduced;
        for (int i = 17; i < 24; ++i) {
            row[i] = -1;
        }
    }

    grid.sync();
}

extern "C" __global__ void noop_step() {}
"#;

struct HomogeneousTwoGpuEnv {
    major: i32,
    minor: i32,
    total_sms: i32,
}

fn require_two_homogeneous_gpus() -> HomogeneousTwoGpuEnv {
    let driver = Driver::load().expect("CUDA driver must load");
    let count = driver
        .visible_device_uuids()
        .expect("visible_device_uuids")
        .len();
    assert!(
        count >= 2,
        "expected at least 2 visible CUDA devices, found {count}"
    );
    assert!(
        driver.green_ctx.is_some(),
        "CUDA driver must support Green Contexts"
    );
    let mut props = [(0i32, 0i32, 0i32); 2];
    unsafe {
        driver.check("cuInit", (driver.init)(0)).unwrap();
        for (idx, slot) in props.iter_mut().enumerate() {
            let mut dev = 0i32;
            driver
                .check("cuDeviceGet", (driver.device)(&mut dev, idx as i32))
                .unwrap();
            let attr = |code: i32| {
                let mut val = 0i32;
                driver
                    .check(
                        "cuDeviceGetAttribute",
                        (driver.device_attribute)(&mut val, code, dev),
                    )
                    .unwrap();
                val
            };
            *slot = (attr(75), attr(76), attr(16));
        }
    }
    assert_eq!(
        props[0], props[1],
        "expected two homogeneous CUDA devices (major, minor, sm_count), got {:?} vs {:?}",
        props[0], props[1]
    );
    assert!(
        props[0].2 >= 16,
        "expected at least 16 SMs per GPU, got {}",
        props[0].2
    );
    HomogeneousTwoGpuEnv {
        major: props[0].0,
        minor: props[0].1,
        total_sms: props[0].2,
    }
}

fn compile_test_cubin(dir: &Path, major: i32, minor: i32) -> Vec<u8> {
    let cu_path = dir.join("multi_rank_pw_test.cu");
    let cubin_path = dir.join("multi_rank_pw_test.cubin");
    std::fs::write(&cu_path, TEST_CU_SOURCE).unwrap();
    let nvcc = ["/usr/local/cuda-13.2/bin/nvcc", "/usr/local/cuda/bin/nvcc", "/opt/cuda/bin/nvcc"]
        .into_iter()
        .find(|p| Path::new(p).exists())
        .unwrap_or("nvcc");
    let arch = if (major, minor) == (10, 3) {
        format!("-arch=sm_{major}{minor}a")
    } else {
        format!("-arch=sm_{major}{minor}")
    };
    let output = Command::new(nvcc)
        .args([
            "-cubin",
            "-O3",
            &arch,
            cu_path.to_str().unwrap(),
            "-o",
            cubin_path.to_str().unwrap(),
        ])
        .output()
        .expect("nvcc must be installed to compile CUDA test kernels");
    assert!(
        output.status.success(),
        "nvcc failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    std::fs::read(&cubin_path).unwrap()
}

fn encode_record(bytes: Vec<u8>, out: &mut Vec<u8>) {
    out.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
    out.extend_from_slice(&bytes);
}

fn ptr_blob(allocation: &str, offset: u64) -> rt_wire::Blob {
    rt_wire::Blob {
        data: vec![0u8; 8],
        relocations: vec![rt_wire::Relocation {
            offset: 0,
            target: Some(rt_wire::Reference {
                allocation: allocation.into(),
                offset,
            }),
            kind: 0,
        }],
    }
}

fn i32_blob(value: i32) -> rt_wire::Blob {
    rt_wire::Blob {
        data: value.to_le_bytes().to_vec(),
        relocations: vec![],
    }
}

fn scalar_launch_attr(id: i32, value: u32) -> rt_wire::Attribute {
    let mut data = vec![0u8; 64];
    data[0..4].copy_from_slice(&value.to_le_bytes());
    rt_wire::Attribute {
        id,
        value: Some(rt_wire::Blob {
            data,
            relocations: vec![],
        }),
    }
}

struct CoreFixtureConfig {
    va_base: u64,
    host_va: u64,
    worker_sm_count: u32,
    collective_grid_x: u32,
    collective_block_x: u32,
    rank1_tuning_fail: bool,
    rank1_token_mismatch: i32,
}

fn publish_two_rank_core(
    dir: &Path,
    env: &HomogeneousTwoGpuEnv,
    cubin_bytes: &[u8],
    cfg: &CoreFixtureConfig,
) -> Publisher {
    let r0_io_va = cfg.va_base;
    let r0_state_va = cfg.va_base + (4 << 20);
    let r1_io_va = cfg.va_base + (32 << 20);
    let r1_state_va = cfg.va_base + (36 << 20);

    let zero_payload = vec![0u8; 64];
    let zero_id = PayloadId::of(&zero_payload);
    let zero_path = dir.join("zero_init.bin");
    std::fs::write(&zero_path, &zero_payload).unwrap();

    let cubin_path = dir.join("multi_rank_pw.cubin");
    std::fs::write(&cubin_path, cubin_bytes).unwrap();

    let mut worker_graph_bytes = Vec::new();
    encode_record(
        rt_wire::Node {
            operation: Some(rt_wire::node::Operation::Kernel(rt_wire::Kernel {
                function: 0,
                grid: vec![1, 1, 1],
                block: vec![32, 1, 1],
                shared: 0,
                arguments: vec![
                    ptr_blob("worker_ctrl", 0),
                    ptr_blob("worker_ctrl", 64),
                    ptr_blob("peer_r1", 4096),
                ],
                attributes: vec![],
                cooperative_grid_policy: 0,
            })),
        }
        .encode_to_vec(),
        &mut worker_graph_bytes,
    );

    let mut r0_tune_bytes = Vec::new();
    encode_record(
        rt_wire::Node {
            operation: Some(rt_wire::node::Operation::Kernel(rt_wire::Kernel {
                function: 1,
                grid: vec![1, 1, 1],
                block: vec![32, 1, 1],
                shared: 0,
                arguments: vec![
                    ptr_blob("worker_ctrl", 64),
                    ptr_blob("io_buf_r0", 4096),
                    ptr_blob("io_buf_r0", 512),
                    ptr_blob("io_buf_r0", 768),
                ],
                attributes: vec![],
                cooperative_grid_policy: 0,
            })),
        }
        .encode_to_vec(),
        &mut r0_tune_bytes,
    );

    let mut r1_tune_bytes = Vec::new();
    encode_record(
        rt_wire::Node {
            operation: Some(rt_wire::node::Operation::Kernel(rt_wire::Kernel {
                function: 2,
                grid: vec![1, 1, 1],
                block: vec![32, 1, 1],
                shared: 0,
                arguments: vec![
                    ptr_blob("io_buf_r1", 4096),
                    ptr_blob("io_buf_r1", 512),
                    ptr_blob("io_buf_r1", 768),
                    i32_blob(if cfg.rank1_tuning_fail { 1 } else { 0 }),
                ],
                attributes: vec![],
                cooperative_grid_policy: 0,
            })),
        }
        .encode_to_vec(),
        &mut r1_tune_bytes,
    );

    let make_collective_graph = |local_alloc: &str, peer_alloc: &str, mismatch: i32| {
        let mut bytes = Vec::new();
        encode_record(
            rt_wire::Node {
                operation: Some(rt_wire::node::Operation::Kernel(rt_wire::Kernel {
                    function: 3,
                    grid: vec![cfg.collective_grid_x, 1, 1],
                    block: vec![cfg.collective_block_x, 1, 1],
                    shared: 0,
                    arguments: vec![
                        ptr_blob(local_alloc, 0),
                        ptr_blob(local_alloc, 64),
                        ptr_blob(local_alloc, 512),
                        ptr_blob(local_alloc, 4096),
                        ptr_blob(peer_alloc, 4096),
                        ptr_blob(local_alloc, 1024),
                        i32_blob(mismatch),
                    ],
                    attributes: vec![scalar_launch_attr(CU_LAUNCH_ATTRIBUTE_COOPERATIVE, 1)],
                    cooperative_grid_policy: rt_wire::CooperativeGridPolicy::ClampLargestAxis as i32,
                })),
            }
            .encode_to_vec(),
            &mut bytes,
        );
        bytes
    };

    let r0_decode_bytes = make_collective_graph("io_buf_r0", "peer_r1", 0);
    let r1_decode_bytes = make_collective_graph("io_buf_r1", "peer_r0", cfg.rank1_token_mismatch);

    let mut noop_graph_bytes = Vec::new();
    encode_record(
        rt_wire::Node {
            operation: Some(rt_wire::node::Operation::Kernel(rt_wire::Kernel {
                function: 4,
                grid: vec![1, 1, 1],
                block: vec![1, 1, 1],
                shared: 0,
                arguments: vec![],
                attributes: vec![],
                cooperative_grid_policy: 0,
            })),
        }
        .encode_to_vec(),
        &mut noop_graph_bytes,
    );

    let write_res = |name: &str, data: &[u8]| {
        let p = dir.join(name);
        std::fs::write(&p, data).unwrap();
        p
    };
    let worker_graph_path = write_res("g_worker.bin", &worker_graph_bytes);
    let r0_tune_path = write_res("g_r0_tune.bin", &r0_tune_bytes);
    let r1_tune_path = write_res("g_r1_tune.bin", &r1_tune_bytes);
    let r0_decode_path = write_res("g_r0_decode.bin", &r0_decode_bytes);
    let r1_decode_path = write_res("g_r1_decode.bin", &r1_decode_bytes);
    let noop_graph_path = write_res("g_noop.bin", &noop_graph_bytes);

    let buf = |name: &str,
               alloc: &str,
               offset: u64,
               nbytes: u64,
               dtype: &str,
               shape: Vec<u64>,
               strides: Vec<u64>| rt_wire::Buffer {
        name: name.into(),
        reference: Some(rt_wire::Reference {
            allocation: alloc.into(),
            offset,
        }),
        nbytes,
        dtype: dtype.into(),
        shape,
        strides,
    };

    let peer_decls = vec![
        rt_wire::PeerMemory {
            owner: 0,
            address: r0_io_va,
            nbytes: SLAB_BYTES,
            readers: vec![0, 1],
        },
        rt_wire::PeerMemory {
            owner: 1,
            address: r1_io_va,
            nbytes: SLAB_BYTES,
            readers: vec![0, 1],
        },
    ];

    let common_functions = vec![
        core_wire::Function {
            module: "pw_mod".into(),
            symbol: "worker_spin".into(),
            parameter_sizes: vec![8, 8, 8],
            attributes: vec![],
        },
        core_wire::Function {
            module: "pw_mod".into(),
            symbol: "rank0_startup_tune".into(),
            parameter_sizes: vec![8, 8, 8, 8],
            attributes: vec![],
        },
        core_wire::Function {
            module: "pw_mod".into(),
            symbol: "rank1_startup_tune".into(),
            parameter_sizes: vec![8, 8, 8, 4],
            attributes: vec![],
        },
        core_wire::Function {
            module: "pw_mod".into(),
            symbol: "collective_decode_step".into(),
            parameter_sizes: vec![8, 8, 8, 8, 8, 8, 4],
            attributes: vec![],
        },
        core_wire::Function {
            module: "pw_mod".into(),
            symbol: "noop_step".into(),
            parameter_sizes: vec![],
            attributes: vec![],
        },
    ];

    let mut common_exec_graphs = vec![rt_wire::ExecutionGraph {
        name: "decode_b1".into(),
        kind: "decode".into(),
        sampling_mode: "general".into(),
        batch_capacity: 1,
        token_capacity: 1,
        prefill_capacity: 0,
        estimated_duration_ns: 1000,
        input_bindings: vec![
            rt_wire::InputBinding {
                buffer_name: "frame_index".into(),
                host_offset: 0,
                nbytes: 4,
            },
            rt_wire::InputBinding {
                buffer_name: "submission_sequence".into(),
                host_offset: 8,
                nbytes: 8,
            },
        ],
        tuned_bindings: vec![rt_wire::TunedBinding {
            buffer: "tuned_val".into(),
            tuning_graph: "startup_tune".into(),
        }],
        ..Default::default()
    }];
    for kind in ["init", "restore", "snapshot", "resume"] {
        common_exec_graphs.push(rt_wire::ExecutionGraph {
            name: format!("{kind}_b1"),
            kind: kind.into(),
            sampling_mode: "general".into(),
            batch_capacity: 1,
            token_capacity: 1,
            prefill_capacity: 0,
            estimated_duration_ns: 1000,
            input_bindings: vec![
                rt_wire::InputBinding {
                    buffer_name: "frame_index".into(),
                    host_offset: 0,
                    nbytes: 4,
                },
                rt_wire::InputBinding {
                    buffer_name: "submission_sequence".into(),
                    host_offset: 8,
                    nbytes: 8,
                },
            ],
            ..Default::default()
        });
    }

    let rank0_exec = rt_wire::Execution {
        abi_version: 5,
        max_active: 1,
        input_frame_bytes: 64,
        completion_token_capacity: 8,
        buffers: vec![
            buf("frame_index", "io_buf_r0", 0, 4, "int32", vec![1], vec![1]),
            buf("submission_sequence", "io_buf_r0", 64, 8, "int64", vec![1], vec![1]),
            buf("memory_capacity", "io_buf_r0", 256, 16, "int64", vec![2], vec![1]),
            buf("tuned_val", "io_buf_r0", 512, 4, "int32", vec![1], vec![1]),
            buf("tuning_status", "io_buf_r0", 768, 4, "int32", vec![1], vec![1]),
            buf("local_ready", "io_buf_r0", 4096, 4, "int32", vec![1], vec![1]),
            buf(
                "completion_records",
                "io_buf_r0",
                1024,
                2 * 24 * 8,
                "int64",
                vec![2, 1, 24],
                vec![24, 24, 1],
            ),
            buf(
                "state_pool",
                "state_pool_r0",
                0,
                (STATE_ROWS + 1) * STATE_UNIT_BYTES,
                "uint8",
                vec![STATE_ROWS + 1, STATE_UNIT_BYTES],
                vec![STATE_UNIT_BYTES, 1],
            ),
        ],
        graphs: common_exec_graphs.clone(),
        tuning_graphs: vec![rt_wire::TuningGraph {
            name: "startup_tune".into(),
            outputs: vec!["tuned_val".into(), "local_ready".into()],
            status_buffer: "tuning_status".into(),
        }],
        persistent_workers: vec![rt_wire::PersistentWorker {
            worker_sm_count: cfg.worker_sm_count,
            graph: "worker_spin".into(),
            stop_flag: Some(rt_wire::Reference {
                allocation: "worker_ctrl".into(),
                offset: 0,
            }),
            metrics: Some(rt_wire::Reference {
                allocation: "worker_ctrl".into(),
                offset: 64,
            }),
            metrics_count: 4,
        }],
        ..Default::default()
    };

    let rank1_exec = rt_wire::Execution {
        abi_version: 5,
        max_active: 1,
        input_frame_bytes: 64,
        completion_token_capacity: 8,
        buffers: vec![
            buf("frame_index", "io_buf_r1", 0, 4, "int32", vec![1], vec![1]),
            buf("submission_sequence", "io_buf_r1", 64, 8, "int64", vec![1], vec![1]),
            buf("memory_capacity", "io_buf_r1", 256, 16, "int64", vec![2], vec![1]),
            buf("tuned_val", "io_buf_r1", 512, 4, "int32", vec![1], vec![1]),
            buf("tuning_status", "io_buf_r1", 768, 4, "int32", vec![1], vec![1]),
            buf("local_ready", "io_buf_r1", 4096, 4, "int32", vec![1], vec![1]),
            buf(
                "completion_records",
                "io_buf_r1",
                1024,
                2 * 24 * 8,
                "int64",
                vec![2, 1, 24],
                vec![24, 24, 1],
            ),
            buf(
                "state_pool",
                "state_pool_r1",
                0,
                (STATE_ROWS + 1) * STATE_UNIT_BYTES,
                "uint8",
                vec![STATE_ROWS + 1, STATE_UNIT_BYTES],
                vec![STATE_UNIT_BYTES, 1],
            ),
        ],
        graphs: common_exec_graphs.clone(),
        tuning_graphs: vec![rt_wire::TuningGraph {
            name: "startup_tune".into(),
            outputs: vec!["tuned_val".into(), "local_ready".into()],
            status_buffer: "tuning_status".into(),
        }],
        persistent_workers: vec![],
        ..Default::default()
    };

    let zero_initializer = |alloc: &str| core_wire::Initializer {
        allocation: alloc.into(),
        destination_offset: 0,
        source: Some(core_wire::PayloadUse {
            slice: Some(core_wire::PayloadSlice {
                payload_id: zero_id.as_bytes().to_vec(),
                offset: 0,
                nbytes: zero_payload.len() as u64,
            }),
            role: core_wire::PayloadRole::Weights as i32,
        }),
    };

    let deployment_id = format!("sm{}{}-tp2", env.major, env.minor);
    let rank0_body = core_wire::RankBody {
        rank: 0,
        deployment_id: deployment_id.clone(),
        context: Some(rt_wire::Context::default()),
        reservations: vec![rt_wire::Reservation {
            address: cfg.va_base,
            nbytes: 512 << 20,
        }],
        allocations: vec![
            core_wire::Allocation {
                name: "worker_ctrl".into(),
                nbytes: SLAB_BYTES,
                alignment: SLAB_BYTES,
                address: Some(cfg.host_va),
                memory: rt_wire::Memory::MappedHost as i32,
                sizing: None,
                relocations: vec![],
            },
            core_wire::Allocation {
                name: "io_buf_r0".into(),
                nbytes: SLAB_BYTES,
                alignment: SLAB_BYTES,
                address: Some(r0_io_va),
                memory: rt_wire::Memory::Device as i32,
                sizing: None,
                relocations: vec![],
            },
            core_wire::Allocation {
                name: "state_pool_r0".into(),
                nbytes: 0,
                alignment: SLAB_BYTES,
                address: Some(r0_state_va),
                memory: rt_wire::Memory::Device as i32,
                sizing: Some(rt_wire::Sizing {
                    capacity: 0,
                    unit_bytes: STATE_UNIT_BYTES,
                    minimum: STATE_ROWS,
                    maximum: STATE_ROWS + 1,
                    pin_in_device: false,
                }),
                relocations: vec![],
            },
            core_wire::Allocation {
                name: "peer_r1".into(),
                nbytes: SLAB_BYTES,
                alignment: SLAB_BYTES,
                address: Some(r1_io_va),
                memory: rt_wire::Memory::Peer as i32,
                sizing: None,
                relocations: vec![],
            },
        ],
        initializers: vec![zero_initializer("io_buf_r0")],
        modules: vec![core_wire::Module {
            name: "pw_mod".into(),
            cubin: 0,
            globals: vec![],
        }],
        functions: common_functions.clone(),
        graphs: vec![
            core_wire::Graph {
                name: "worker_spin".into(),
                flags: 0,
                resource: 1,
                node_count: 1,
                edge_count: 0,
                functions: vec![0],
                min_compute_sms: 0,
                max_cluster_size: 0,
            },
            core_wire::Graph {
                name: "startup_tune".into(),
                flags: 0,
                resource: 2,
                node_count: 1,
                edge_count: 0,
                functions: vec![1],
                min_compute_sms: 0,
                max_cluster_size: 0,
            },
            core_wire::Graph {
                name: "decode_b1".into(),
                flags: 0,
                resource: 3,
                node_count: 1,
                edge_count: 0,
                functions: vec![3],
                min_compute_sms: 0,
                max_cluster_size: 0,
            },
            core_wire::Graph {
                name: "init_b1".into(),
                flags: 0,
                resource: 4,
                node_count: 1,
                edge_count: 0,
                functions: vec![4],
                min_compute_sms: 0,
                max_cluster_size: 0,
            },
            core_wire::Graph {
                name: "restore_b1".into(),
                flags: 0,
                resource: 4,
                node_count: 1,
                edge_count: 0,
                functions: vec![4],
                min_compute_sms: 0,
                max_cluster_size: 0,
            },
            core_wire::Graph {
                name: "snapshot_b1".into(),
                flags: 0,
                resource: 4,
                node_count: 1,
                edge_count: 0,
                functions: vec![4],
                min_compute_sms: 0,
                max_cluster_size: 0,
            },
            core_wire::Graph {
                name: "resume_b1".into(),
                flags: 0,
                resource: 4,
                node_count: 1,
                edge_count: 0,
                functions: vec![4],
                min_compute_sms: 0,
                max_cluster_size: 0,
            },
        ],
        peers: peer_decls.clone(),
        execution: Some(rank0_exec),
        ..Default::default()
    };

    let rank1_body = core_wire::RankBody {
        rank: 1,
        deployment_id: deployment_id.clone(),
        context: Some(rt_wire::Context::default()),
        reservations: vec![rt_wire::Reservation {
            address: cfg.va_base,
            nbytes: 512 << 20,
        }],
        allocations: vec![
            core_wire::Allocation {
                name: "io_buf_r1".into(),
                nbytes: SLAB_BYTES,
                alignment: SLAB_BYTES,
                address: Some(r1_io_va),
                memory: rt_wire::Memory::Device as i32,
                sizing: None,
                relocations: vec![],
            },
            core_wire::Allocation {
                name: "state_pool_r1".into(),
                nbytes: 0,
                alignment: SLAB_BYTES,
                address: Some(r1_state_va),
                memory: rt_wire::Memory::Device as i32,
                sizing: Some(rt_wire::Sizing {
                    capacity: 0,
                    unit_bytes: STATE_UNIT_BYTES,
                    minimum: STATE_ROWS,
                    maximum: STATE_ROWS + 1,
                    pin_in_device: false,
                }),
                relocations: vec![],
            },
            core_wire::Allocation {
                name: "peer_r0".into(),
                nbytes: SLAB_BYTES,
                alignment: SLAB_BYTES,
                address: Some(r0_io_va),
                memory: rt_wire::Memory::Peer as i32,
                sizing: None,
                relocations: vec![],
            },
        ],
        initializers: vec![zero_initializer("io_buf_r1")],
        modules: vec![core_wire::Module {
            name: "pw_mod".into(),
            cubin: 0,
            globals: vec![],
        }],
        functions: common_functions,
        graphs: vec![
            core_wire::Graph {
                name: "startup_tune".into(),
                flags: 0,
                resource: 1,
                node_count: 1,
                edge_count: 0,
                functions: vec![2],
                min_compute_sms: 0,
                max_cluster_size: 0,
            },
            core_wire::Graph {
                name: "decode_b1".into(),
                flags: 0,
                resource: 2,
                node_count: 1,
                edge_count: 0,
                functions: vec![3],
                min_compute_sms: 0,
                max_cluster_size: 0,
            },
            core_wire::Graph {
                name: "init_b1".into(),
                flags: 0,
                resource: 3,
                node_count: 1,
                edge_count: 0,
                functions: vec![4],
                min_compute_sms: 0,
                max_cluster_size: 0,
            },
            core_wire::Graph {
                name: "restore_b1".into(),
                flags: 0,
                resource: 3,
                node_count: 1,
                edge_count: 0,
                functions: vec![4],
                min_compute_sms: 0,
                max_cluster_size: 0,
            },
            core_wire::Graph {
                name: "snapshot_b1".into(),
                flags: 0,
                resource: 3,
                node_count: 1,
                edge_count: 0,
                functions: vec![4],
                min_compute_sms: 0,
                max_cluster_size: 0,
            },
            core_wire::Graph {
                name: "resume_b1".into(),
                flags: 0,
                resource: 3,
                node_count: 1,
                edge_count: 0,
                functions: vec![4],
                min_compute_sms: 0,
                max_cluster_size: 0,
            },
        ],
        peers: peer_decls,
        execution: Some(rank1_exec),
        ..Default::default()
    };

    let serving_contract = rt_wire::ServingContract {
        model_id: "test-rank0-pw-tp2".into(),
        identity: format!("test-rank0-pw-tp2-sm{}{}", env.major, env.minor),
        max_sequence_tokens: 16,
        prefill_chunk_size: 1,
        pages: 0,
        state_rows: STATE_ROWS,
        snapshots: 0,
        page_tokens: 0,
        model_contract: Some(rt_wire::ModelContract {
            version: 3,
            vocabulary: 1024,
            input_vocabulary: 1024,
            vision: Some(rt_wire::VisionCapacity::default()),
            cache: Some(rt_wire::CacheContract {
                page_tokens: 0,
                regions: vec![],
                page_tables: vec![],
                codec_layout: None,
            }),
            frontend: Some(rt_wire::FrontendContract::default()),
            graphs: vec![
                rt_wire::GraphContract {
                    graph: "decode_b1".into(),
                    kind: rt_wire::GraphOperation::Decode as i32,
                    state_rows_per_request: 1,
                    ..Default::default()
                },
                rt_wire::GraphContract {
                    graph: "init_b1".into(),
                    kind: rt_wire::GraphOperation::Init as i32,
                    state_rows_per_request: 1,
                    ..Default::default()
                },
                rt_wire::GraphContract {
                    graph: "restore_b1".into(),
                    kind: rt_wire::GraphOperation::Restore as i32,
                    state_rows_per_request: 1,
                    ..Default::default()
                },
                rt_wire::GraphContract {
                    graph: "snapshot_b1".into(),
                    kind: rt_wire::GraphOperation::Snapshot as i32,
                    state_rows_per_request: 1,
                    ..Default::default()
                },
                rt_wire::GraphContract {
                    graph: "resume_b1".into(),
                    kind: rt_wire::GraphOperation::Resume as i32,
                    state_rows_per_request: 1,
                    ..Default::default()
                },
            ],
            ..Default::default()
        }),
        ..Default::default()
    };

    let rng = ring::rand::SystemRandom::new();
    let pkcs8 = Ed25519KeyPair::generate_pkcs8(&rng).unwrap();
    let key = Ed25519KeyPair::from_pkcs8(pkcs8.as_ref()).unwrap();
    let public_key: [u8; 32] = key.public_key().as_ref().try_into().unwrap();
    let publisher = Publisher {
        name: "MultiRankPwTest".into(),
        namespace: "pwtest".into(),
        public_key,
        development: false,
    };

    let payload_entry = |rel: &str| export::PublishPayload {
        role: core_wire::PayloadRole::Weights,
        relative: rel.into(),
        tensor: Some(container::COMPANION_TENSOR.into()),
        source: container::Slice::new(
            Arc::new(std::fs::File::open(&zero_path).unwrap()),
            0,
            zero_payload.len() as u64,
        )
        .unwrap()
        .into(),
        id: zero_id,
    };

    let request = export::PublishRequest {
        core: core_wire::CoreBody {
            model_identity: "test-rank0-pw-tp2".into(),
            hardware_identity: format!("sm{}{}", env.major, env.minor),
            frontend: Some(rt_wire::FrontendSettings {
                tokenizer: Some(rt_wire::TokenizerSettings::default()),
                eos_token_ids: vec![2],
                ..Default::default()
            }),
            sampling_defaults: Some(rt_wire::DefaultSamplingParameters {
                seed: Some(0),
                temperature: Some(1.0),
                top_k: Some(0),
                top_p: Some(1.0),
                min_p: Some(0.0),
                repetition_penalty: Some(1.0),
                presence_penalty: Some(0.0),
                frequency_penalty: Some(0.0),
                ranges: None,
            }),
            publisher: Some(core_wire::PublisherMetadata {
                namespace: "pwtest".into(),
                official_source: "https://huggingface.co/pwtest/model".into(),
                ..Default::default()
            }),
            ..Default::default()
        },
        payloads: vec![],
        deployments: vec![export::PublishDeployment {
            payloads: vec![],
            body: core_wire::DeploymentBody {
                deployment_id,
                architecture: vec![env.major, env.minor],
                tensor_parallel: 2,
                contract: Some(serving_contract),
                ..Default::default()
            },
            ranks: vec![
                export::PublishRank {
                    body: rank0_body,
                    payloads: vec![payload_entry("weights/rank0.safetensors")],
                    resources: vec![
                        export::PublishResource {
                            kind: core_wire::ExecutableKind::Cubin,
                            path: cubin_path.clone(),
                            nbytes: cubin_bytes.len() as u64,
                        },
                        export::PublishResource {
                            kind: core_wire::ExecutableKind::Graph,
                            path: worker_graph_path,
                            nbytes: worker_graph_bytes.len() as u64,
                        },
                        export::PublishResource {
                            kind: core_wire::ExecutableKind::Graph,
                            path: r0_tune_path,
                            nbytes: r0_tune_bytes.len() as u64,
                        },
                        export::PublishResource {
                            kind: core_wire::ExecutableKind::Graph,
                            path: r0_decode_path,
                            nbytes: r0_decode_bytes.len() as u64,
                        },
                        export::PublishResource {
                            kind: core_wire::ExecutableKind::Graph,
                            path: noop_graph_path.clone(),
                            nbytes: noop_graph_bytes.len() as u64,
                        },
                    ],
                },
                export::PublishRank {
                    body: rank1_body,
                    payloads: vec![payload_entry("weights/rank1.safetensors")],
                    resources: vec![
                        export::PublishResource {
                            kind: core_wire::ExecutableKind::Cubin,
                            path: cubin_path,
                            nbytes: cubin_bytes.len() as u64,
                        },
                        export::PublishResource {
                            kind: core_wire::ExecutableKind::Graph,
                            path: r1_tune_path,
                            nbytes: r1_tune_bytes.len() as u64,
                        },
                        export::PublishResource {
                            kind: core_wire::ExecutableKind::Graph,
                            path: r1_decode_path,
                            nbytes: r1_decode_bytes.len() as u64,
                        },
                        export::PublishResource {
                            kind: core_wire::ExecutableKind::Graph,
                            path: noop_graph_path,
                            nbytes: noop_graph_bytes.len() as u64,
                        },
                    ],
                },
            ],
        }],
        core_id: [42u8; 32],
        public_key,
        accepted: "pwtest".into(),
        no_weights: false,
    };

    export::publish(&request, &key, export::Destination::Directory(dir)).unwrap();
    publisher
}

fn load_two_rank_model(dir: &Path, publisher: &Publisher) -> crate::Result<NativeModel> {
    let verified = VerifiedCore::open(dir, std::slice::from_ref(publisher), None)?;
    let authorized = verified.authorize("pwtest", false)?;
    let progress = StartupProgress::silent();
    unsafe { NativeModel::load(authorized, &[0, 1], &LoadOptions::default(), &progress) }
}

fn run_collective_step(executor: &mut RankExecutor, expected_seq: u64) {
    let fence = executor
        .submit(0, &[], false)
        .expect("submit collective step")
        .expect("expected submission fence");
    let deadline = Instant::now() + Duration::from_secs(5);
    let done = loop {
        if let Some(completion) = executor.poll().expect("poll collective step") {
            break completion;
        }
        assert!(
            Instant::now() < deadline,
            "collective step seq={expected_seq} timed out"
        );
        std::thread::yield_now();
    };
    assert_eq!(done.fence, fence);
    let expected_reduced = (30 + 2 * expected_seq) as i64;
    assert_eq!(
        done.records[0].token_id, expected_reduced,
        "cross-GPU collective all-reduce mismatch at seq={expected_seq}"
    );
}

fn wait_for_worker_progress(model: &NativeModel, min_iters: u64, label: &str) -> Vec<u64> {
    let deadline = Instant::now() + Duration::from_secs(3);
    loop {
        let snapshot = model.ranks[0]
            .persistent_worker_snapshot()
            .expect("rank 0 persistent worker snapshot");
        if snapshot.counters.first().copied().unwrap_or(0) > min_iters {
            return snapshot.counters;
        }
        assert!(
            Instant::now() < deadline,
            "rank 0 persistent worker did not advance past {min_iters} ({label}): {snapshot:?}"
        );
        std::thread::yield_now();
    }
}

#[test]
#[ignore = "requires two homogeneous CUDA devices supporting Green Contexts and P2P"]
fn two_gpu_rank0_persistent_worker_startup_collectives_sleep_wake_and_teardown() {
    let env = require_two_homogeneous_gpus();
    let stamp = format!(
        "flare-2gpu-pw-live-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    );
    let root = std::env::temp_dir().join(stamp);
    std::fs::create_dir_all(&root).unwrap();
    let cubin = compile_test_cubin(&root, env.major, env.minor);

    // 1. Live cooperative clamp rejection: a peer-accessing cooperative collective captured at
    //    `total_sms` fits full GPU 0 and GPU 1, but would shrink under rank 0's 8-SM persistent
    //    worker Green Context partition and must fail closed at load time.
    {
        let clamp_dir = root.join("clamp-reject");
        std::fs::create_dir_all(&clamp_dir).unwrap();
        let publisher = publish_two_rank_core(
            &clamp_dir,
            &env,
            &cubin,
            &CoreFixtureConfig {
                va_base: 0x800_0000_0000,
                host_va: 0xc00_0000_0000,
                worker_sm_count: 8,
                collective_grid_x: env.total_sms as u32,
                collective_block_x: 1024,
                rank1_tuning_fail: false,
                rank1_token_mismatch: 0,
            },
        );
        let err = match load_two_rank_model(&clamp_dir, &publisher) {
            Ok(_) => panic!(
                "expected peer-accessing cooperative kernel at grid={} to fail load under rank-0 Green Context",
                env.total_sms
            ),
            Err(err) => err.to_string(),
        };
        assert!(
            err.contains("cooperative") && err.contains("persistent worker"),
            "unexpected clamp rejection error: {err}"
        );
    }

    // 2. Peer startup failure: rank 1's startup_tune returns status=1; ThreadedExecutor::new must
    //    fail and rank 0's persistent worker must NEVER launch (state=Idle, metrics[0]==0).
    {
        let fail_dir = root.join("peer-startup-fail");
        std::fs::create_dir_all(&fail_dir).unwrap();
        let publisher = publish_two_rank_core(
            &fail_dir,
            &env,
            &cubin,
            &CoreFixtureConfig {
                va_base: 0x840_0000_0000,
                host_va: 0xc10_0000_0000,
                worker_sm_count: 8,
                collective_grid_x: 2,
                collective_block_x: 32,
                rank1_tuning_fail: true,
                rank1_token_mismatch: 0,
            },
        );
        let model = load_two_rank_model(&fail_dir, &publisher).unwrap();
        assert_eq!(
            model.ranks[0].persistent_worker_state(),
            Some(WorkerState::Idle)
        );
        assert_eq!(model.ranks[1].persistent_worker_state(), None);
        let mut manifests = model.manifests().unwrap();
        let rank1_manifest = manifests.pop().unwrap();
        let rank0_manifest = manifests.pop().unwrap();
        let err = match unsafe {
            RankExecutor::new(rank0_manifest, Some(RankPeers::Threads(vec![rank1_manifest])))
        } {
            Ok(_) => panic!("expected peer startup tuning failure to fail RankExecutor::new"),
            Err(err) => err.to_string(),
        };
        assert!(
            err.contains("tuning") || err.contains("rank 1") || err.contains("status"),
            "unexpected startup failure error: {err}"
        );
        // Failed startup tears down rank 0 via `close()`, transitioning the never-launched worker
        // cleanly from Idle -> Stopped without executing on GPU 0.
        assert_eq!(
            model.ranks[0].persistent_worker_state(),
            Some(WorkerState::Stopped),
            "rank 0 persistent worker must transition cleanly to Stopped after peer startup failure"
        );
        let snap = model.ranks[0].persistent_worker_snapshot().unwrap();
        assert_eq!(
            snap.counters,
            vec![0, 0, 0, 0],
            "rank 0 persistent worker must never execute on peer startup failure"
        );
        drop(model);
    }

    // 3. Full live lifecycle: startup ordering, asymmetric Green Context cross-GPU cooperative
    //    collectives, Level 1 and Level 2 VMM sleep/wake barriers, post-wake collectives, and
    //    clean teardown.
    {
        let live_dir = root.join("live-lifecycle");
        std::fs::create_dir_all(&live_dir).unwrap();
        let publisher = publish_two_rank_core(
            &live_dir,
            &env,
            &cubin,
            &CoreFixtureConfig {
                va_base: 0x880_0000_0000,
                host_va: 0xc20_0000_0000,
                worker_sm_count: 8,
                collective_grid_x: 2,
                collective_block_x: 32,
                rank1_tuning_fail: false,
                rank1_token_mismatch: 0,
            },
        );
        let model = load_two_rank_model(&live_dir, &publisher).unwrap();
        assert_eq!(
            model.ranks[0].persistent_worker_state(),
            Some(WorkerState::Idle)
        );
        assert_eq!(model.ranks[1].persistent_worker_state(), None);
        let sleep_controller = model.sleep_controller();
        let mut manifests = model.manifests().unwrap();
        let rank1_manifest = manifests.pop().unwrap();
        let rank0_manifest = manifests.pop().unwrap();

        let mut executor = unsafe {
            RankExecutor::new(rank0_manifest, Some(RankPeers::Threads(vec![rank1_manifest])))
                .unwrap()
        };
        assert_eq!(
            model.ranks[0].persistent_worker_state(),
            Some(WorkerState::Running)
        );

        let before_collectives = wait_for_worker_progress(&model, 0, "after ThreadedExecutor::new");
        assert_eq!(
            before_collectives[2], PEER_TUNING_DONE as u64,
            "rank 0 persistent worker must observe rank 1's startup_tune sentinel on first instruction"
        );
        assert_eq!(
            before_collectives[3], 0,
            "rank 0 persistent worker observed corrupted peer memory before collectives"
        );

        // Execute 6 live cross-GPU cooperative collective steps concurrently with rank 0's worker.
        for seq in 1..=6u64 {
            run_collective_step(&mut executor, seq);
        }
        let after_collectives =
            wait_for_worker_progress(&model, before_collectives[0], "during collectives");
        assert_eq!(after_collectives[3], 0);

        // Level 1 VMM sleep -> wake across both ranks.
        let l1_sleep = sleep_controller.sleep(SleepLevel::Level1).unwrap();
        assert!(
            l1_sleep.reclaimed_bytes > 0,
            "Level 1 sleep must reclaim device VMM bytes: {l1_sleep:?}"
        );
        assert_eq!(
            model.ranks[0].persistent_worker_state(),
            Some(WorkerState::Idle),
            "rank 0 persistent worker must pause to Idle during VMM sleep"
        );
        let paused_snap = model.ranks[0].persistent_worker_snapshot().unwrap();
        assert_eq!(
            paused_snap.counters[1], 1,
            "rank 0 persistent worker must record clean exit sentinel on sleep pause"
        );
        assert_eq!(
            paused_snap.counters[3], 0,
            "rank 0 persistent worker must pause before rank 1 unmaps peer VMM memory"
        );

        let l1_wake = sleep_controller.wake().unwrap();
        assert!(l1_wake.restored_bytes > 0, "{l1_wake:?}");
        assert_eq!(
            model.ranks[0].persistent_worker_state(),
            Some(WorkerState::Running)
        );
        let after_l1_wake =
            wait_for_worker_progress(&model, paused_snap.counters[0], "after Level 1 wake");
        assert_eq!(after_l1_wake[2], PEER_TUNING_DONE as u64);
        assert_eq!(after_l1_wake[3], 0);

        for seq in 7..=10u64 {
            run_collective_step(&mut executor, seq);
        }

        // Level 2 VMM sleep -> wake (direct-I/O reload + tuning_output_spans restore + peer re-grant).
        let l2_sleep = sleep_controller.sleep(SleepLevel::Level2).unwrap();
        assert!(
            l2_sleep.reclaimed_bytes > 0,
            "Level 2 sleep must reclaim device VMM bytes: {l2_sleep:?}"
        );
        assert_eq!(
            model.ranks[0].persistent_worker_state(),
            Some(WorkerState::Idle)
        );
        let l2_paused = model.ranks[0].persistent_worker_snapshot().unwrap();
        assert_eq!(l2_paused.counters[1], 1);
        assert_eq!(l2_paused.counters[3], 0);

        let l2_wake = sleep_controller.wake().unwrap();
        assert!(l2_wake.restored_bytes > 0, "{l2_wake:?}");
        assert_eq!(
            model.ranks[0].persistent_worker_state(),
            Some(WorkerState::Running)
        );
        let after_l2_wake =
            wait_for_worker_progress(&model, l2_paused.counters[0], "after Level 2 wake");
        assert_eq!(after_l2_wake[2], PEER_TUNING_DONE as u64);
        assert_eq!(after_l2_wake[3], 0);

        for seq in 11..=14u64 {
            run_collective_step(&mut executor, seq);
        }

        let shutdown = executor.close();
        assert!(
            shutdown.drained && shutdown.error.is_none(),
            "clean two-GPU shutdown failed: {shutdown:?}"
        );
        assert_eq!(
            model.ranks[0].persistent_worker_state(),
            Some(WorkerState::Stopped)
        );
        let final_snap = model.ranks[0].persistent_worker_snapshot().unwrap();
        assert_eq!(final_snap.counters[1], 1, "worker exit sentinel not set on close");
        assert_eq!(final_snap.counters[3], 0, "worker observed peer read corruption");
        drop(executor);
        drop(sleep_controller);
        drop(model);
    }

    // 4. Live poisoned peer failure -> ThreadedExecutor::close takes abandon() and stops rank 0's
    //    persistent worker before retaining GPU resources.
    {
        let abandon_dir = root.join("peer-abandon");
        std::fs::create_dir_all(&abandon_dir).unwrap();
        let publisher = publish_two_rank_core(
            &abandon_dir,
            &env,
            &cubin,
            &CoreFixtureConfig {
                va_base: 0x8c0_0000_0000,
                host_va: 0xc30_0000_0000,
                worker_sm_count: 8,
                collective_grid_x: 2,
                collective_block_x: 32,
                rank1_tuning_fail: false,
                rank1_token_mismatch: 1,
            },
        );
        let model = load_two_rank_model(&abandon_dir, &publisher).unwrap();
        let mut manifests = model.manifests().unwrap();
        let rank1_manifest = manifests.pop().unwrap();
        let rank0_manifest = manifests.pop().unwrap();
        let mut executor = unsafe {
            RankExecutor::new(rank0_manifest, Some(RankPeers::Threads(vec![rank1_manifest])))
                .unwrap()
        };
        let running = wait_for_worker_progress(&model, 0, "before peer agreement mismatch");
        assert_eq!(running[2], PEER_TUNING_DONE as u64);

        executor.submit(0, &[], false).unwrap().unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        let poll_err = loop {
            match executor.poll() {
                Ok(None) => {
                    assert!(Instant::now() < deadline, "expected peer mismatch error");
                    std::thread::yield_now();
                }
                Ok(Some(c)) => panic!("expected peer mismatch error, got completion {c:?}"),
                Err(err) => break err.to_string(),
            }
        };
        assert!(
            poll_err.contains("completion record")
                || poll_err.contains("rank 1")
                || poll_err.contains("disagree")
                || poll_err.contains("mismatch"),
            "unexpected peer mismatch error: {poll_err}"
        );

        let shutdown = executor.close();
        assert!(
            !shutdown.drained && shutdown.error.is_some(),
            "poisoned close must take abandon(): {shutdown:?}"
        );
        assert_eq!(
            model.ranks[0].persistent_worker_state(),
            Some(WorkerState::Stopped),
            "abandon() must stop rank 0's persistent worker on live hardware"
        );
        let stopped_snap = model.ranks[0].persistent_worker_snapshot().unwrap();
        assert_eq!(
            stopped_snap.counters[1], 1,
            "rank 0 persistent worker must exit cleanly when stopped by abandon()"
        );
        // Mirror DrainGuard: retain unconfirmed-drain GPU resources until process exit.
        std::mem::forget(executor);
        std::mem::forget(model);
    }

    let _ = std::fs::remove_dir_all(&root);
}
