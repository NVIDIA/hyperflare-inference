/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! End-to-end same-host disaggregated Prefill/Decode integration tests using a
//! real in-process `selene-manager`, real `PooledStore` UDS/SHM sessions over
//! `SimulatedGpu`, and real HTTP/1.1 + WebSocket + HTTP/2 gRPC Helios servers.

use super::*;
use crate::server::{
    HandoffPolicy,
    continuations::ContinuationStore,
    grpc::proto::{
        AppendChunk, AppendHeader, AppendRequest, CancelTurn, ConversationMessage,
        CreateContinuationRequest, MessagePart, Role, SessionClientEvent, StartTurn,
        append_request, continuation_service_client::ContinuationServiceClient, message_part,
        session_client_event, session_server_event,
    },
    prefill_client::PrefillPool,
    router,
};
use axum::http::StatusCode;
use flare_selene::{
    Layout,
    geometry::fingerprint,
    memory::MemoryStore,
    pool::{PoolAddress, PoolConfig, PoolStatus, PooledStore},
    shared::{Geometry, RankPlanes, Scope},
    slab::SlabPool,
    testing::{IdentityRegistrar, SimulatedGpu, geometry as selene_geometry},
};
use futures_util::{SinkExt, StreamExt};
use serde_json::{Value, json};
use std::{
    net::SocketAddr,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio_tungstenite::tungstenite::Message as WsMessage;
use tonic::transport::Endpoint;

const DISAGG_TEMPLATE: &str = concat!(
    "{% for m in messages %}<|im_start|>{{ m.role }}\n",
    "{% if m.content is string %}{{ m.content }}{% endif %}",
    "{% if not (loop.last and continue_final_message) %}<|im_end|>\n{% mark %}{% endif %}",
    "{% endfor %}{% if not continue_final_message %}<|im_start|>assistant{{ '\n' }}{% endif %}"
);

#[derive(Default)]
struct StepCounters {
    prefill: AtomicUsize,
    restore: AtomicUsize,
    resume: AtomicUsize,
    decode: AtomicUsize,
    snapshot: AtomicUsize,
}

impl StepCounters {
    fn prefill(&self) -> usize {
        self.prefill.load(Ordering::Acquire)
    }
    fn restore(&self) -> usize {
        self.restore.load(Ordering::Acquire)
    }
    fn resume(&self) -> usize {
        self.resume.load(Ordering::Acquire)
    }
    fn decode(&self) -> usize {
        self.decode.load(Ordering::Acquire)
    }
    fn snapshot(&self) -> usize {
        self.snapshot.load(Ordering::Acquire)
    }
}

struct DisaggExecutor {
    manifest: ExecutionManifest,
    next_fence: u64,
    pending: VecDeque<FrameCompletion>,
    slots: Vec<(i64, i64, i64, i64)>,
    eos: u32,
    reply_token: u32,
    counters: Arc<StepCounters>,
}

impl RuntimeExecutor for DisaggExecutor {
    fn manifest(&self) -> &ExecutionManifest {
        &self.manifest
    }
    fn can_submit_step(&self, _: usize, _: bool, _: bool) -> bool {
        self.pending.is_empty()
    }
    fn next_fence(&self) -> Result<Fence> {
        Ok(Fence(self.next_fence + 1))
    }
    fn submit_step(
        &mut self,
        graph_index: usize,
        uploads: &[crate::execution::Upload<'_>],
        _: bool,
        _: bool,
    ) -> Result<Option<Fence>> {
        self.next_fence += 1;
        let fence = Fence(self.next_fence);
        let kind = self.manifest.graphs[graph_index].kind;
        match kind {
            GraphKind::Prefill | GraphKind::TerminalPrefill => {
                self.counters.prefill.fetch_add(1, Ordering::AcqRel);
            }
            GraphKind::Restore => {
                self.counters.restore.fetch_add(1, Ordering::AcqRel);
            }
            GraphKind::Resume => {
                self.counters.resume.fetch_add(1, Ordering::AcqRel);
            }
            GraphKind::Decode => {
                self.counters.decode.fetch_add(1, Ordering::AcqRel);
            }
            GraphKind::Snapshot => {
                self.counters.snapshot.fetch_add(1, Ordering::AcqRel);
            }
            _ => {}
        }
        let read_i32 = |name: &str| -> Vec<i32> {
            uploads
                .iter()
                .find(|u| u.buffer == name)
                .map(|u| {
                    u.bytes
                        .chunks_exact(4)
                        .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
                        .collect()
                })
                .unwrap_or_default()
        };
        let read_i64 = |name: &str| -> Vec<i64> {
            uploads
                .iter()
                .find(|u| u.buffer == name)
                .map(|u| {
                    u.bytes
                        .chunks_exact(8)
                        .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
                        .collect()
                })
                .unwrap_or_default()
        };

        let mut records = vec![CompletionRecord::default(); self.slots.len()];
        match kind {
            GraphKind::Init | GraphKind::Restore => {
                let slots = read_i32("admission_slots");
                let gens = read_i64("admission_generations");
                let budgets = read_i32("admission_max_new_tokens");
                let consumed_vals = read_i64("state_expected_consumed");
                let count = read_i32("admission_count").first().copied().unwrap_or(1) as usize;
                for row in 0..count.min(slots.len()) {
                    let slot = slots[row] as usize;
                    let generation = gens[row];
                    let budget = i64::from(budgets[row]);
                    let consumed = if kind == GraphKind::Restore {
                        consumed_vals.get(row).copied().unwrap_or(0)
                    } else {
                        0
                    };
                    self.slots[slot] = (generation, consumed, 0, budget);
                    records[slot] = CompletionRecord {
                        generation,
                        submission_sequence: fence.0 as i64,
                        consumed_tokens: consumed,
                        generated_tokens: 0,
                        token_id: -1,
                        status: if budget > 0 { 1 } else { 2 },
                        error_code: 0,
                        reserved: 0,
                        vector: None,
                    };
                }
            }
            GraphKind::Prefill
            | GraphKind::TerminalPrefill
            | GraphKind::Resume
            | GraphKind::Decode => {
                let slots = read_i32("row_slot_ids");
                let gens = read_i64("row_generations");
                let lengths = read_i32("query_lengths");
                let samples = read_i32("sample_enabled");
                let live = read_i32("live_rows").first().copied().unwrap_or(1) as usize;
                for row in 0..live.min(slots.len()) {
                    let slot = slots[row] as usize;
                    let (_, ref mut consumed, ref mut generated, budget) = self.slots[slot];
                    if kind.is_prefill() {
                        *consumed += i64::from(lengths[row]);
                    } else if kind == GraphKind::Decode {
                        *consumed += 1;
                    }
                    let should_sample = budget > 0
                        && *generated < budget
                        && (!kind.is_prefill() || samples.get(row).copied().unwrap_or(0) != 0);
                    let (token_id, status) = if should_sample {
                        *generated += 1;
                        if *generated == 1 && budget > 1 {
                            (i64::from(self.reply_token), 1)
                        } else {
                            (i64::from(self.eos), 2)
                        }
                    } else {
                        (-1, if budget > 0 { 1 } else { 2 })
                    };
                    records[slot] = CompletionRecord {
                        generation: gens[row],
                        submission_sequence: fence.0 as i64,
                        consumed_tokens: *consumed,
                        generated_tokens: *generated,
                        token_id,
                        status,
                        error_code: 0,
                        reserved: 0,
                        vector: None,
                    };
                }
            }
            GraphKind::Snapshot => {
                let slots = read_i32("row_slot_ids");
                let gens = read_i64("row_generations");
                let live = read_i32("live_rows").first().copied().unwrap_or(1) as usize;
                for row in 0..live.min(slots.len()) {
                    let slot = slots[row] as usize;
                    let (_, consumed, generated, budget) = self.slots[slot];
                    records[slot] = CompletionRecord {
                        generation: gens[row],
                        submission_sequence: fence.0 as i64,
                        consumed_tokens: consumed,
                        generated_tokens: generated,
                        token_id: -1,
                        status: if budget > 0 && generated < budget { 1 } else { 2 },
                        error_code: 0,
                        reserved: 0,
                        vector: None,
                    };
                }
            }
            _ => {}
        }
        self.pending.push_back(FrameCompletion {
            fence,
            graph_index,
            records: records.into(),
            logprobs: None,
            prompt_logprobs: None,
            proposal_confidence: None,
            speculative_survival: None,
            outputs: Vec::new(),
            video_outputs: Vec::new(),
            timing: Default::default(),
        });
        Ok(Some(fence))
    }
    fn poll(&mut self) -> Result<Option<FrameCompletion>> {
        Ok(self.pending.pop_front())
    }
    fn park(&self) -> bool {
        false
    }
    fn outstanding(&self) -> usize {
        self.pending.len()
    }
    fn has_copy_gate(&self) -> bool {
        false
    }
    fn set_offload_background_urgent(&self, _: bool) {}
    fn close(&mut self) -> Shutdown {
        Shutdown {
            drained: true,
            error: None,
        }
    }
}

fn disagg_fixture() -> (Fixture, u32) {
    static SERIAL: AtomicUsize = AtomicUsize::new(0);
    let directory = std::env::temp_dir().join(format!(
        "flare-disagg-test-{}-{}",
        std::process::id(),
        SERIAL.fetch_add(1, Ordering::Relaxed)
    ));
    let _ = std::fs::create_dir_all(&directory);
    let mut alphabet: Vec<_> = tokenizers::pre_tokenizers::byte_level::ByteLevel::alphabet()
        .into_iter()
        .collect();
    alphabet.sort_unstable();
    let vocabulary: tokenizers::models::bpe::Vocab = alphabet
        .into_iter()
        .enumerate()
        .map(|(id, ch)| (ch.to_string(), id as u32))
        .collect();
    let mut tokenizer = tokenizers::Tokenizer::new(
        tokenizers::models::bpe::BPE::builder()
            .vocab_and_merges(vocabulary, vec![])
            .build()
            .unwrap(),
    );
    tokenizer.with_pre_tokenizer(Some(
        tokenizers::pre_tokenizers::byte_level::ByteLevel::new(false, true, false),
    ));
    tokenizer.with_decoder(Some(tokenizers::decoders::byte_level::ByteLevel::default()));
    tokenizer
        .add_special_tokens(
            ["<|im_start|>", "<|im_end|>"]
                .map(|s| tokenizers::AddedToken::from(s, true)),
        )
        .unwrap();
    let eos = tokenizer.token_to_id("<|im_end|>").unwrap();
    let reply_token = tokenizer.encode("X", false).unwrap().get_ids()[0];
    let tok_bytes = tokenizer.to_string(false).unwrap();
    let tok_path = directory.join("tokenizer.json");
    let tpl_path = directory.join("chat_template.jinja");
    std::fs::write(&tok_path, &tok_bytes).unwrap();
    std::fs::write(&tpl_path, DISAGG_TEMPLATE).unwrap();
    let frontend = Frontend::load(
        FrontendAssets {
            tokenizer: Asset {
                path: tok_path,
                sha256: format!("{:x}", Sha256::digest(tok_bytes.as_bytes())),
                range: None,
            },
            tokens: crate::frontend::TokenizerSettings::default(),
            chat_template: Some(Asset {
                path: tpl_path,
                sha256: format!("{:x}", Sha256::digest(DISAGG_TEMPLATE.as_bytes())),
                range: None,
            }),
        },
        serde_json::Map::new(),
    )
    .unwrap();
    let _ = std::fs::remove_dir_all(&directory);

    let mut fixture = Fixture::new();
    let vocab_size = frontend.tokenizer().get_vocab_size(true);
    fixture.frontend = frontend;
    fixture.config.identity = [0x42u8; 32];
    fixture.config.eos_token_ids = vec![eos];
    fixture.config.contract.vocabulary = vocab_size;
    fixture.config.contract.input_vocabulary = vocab_size;
    fixture.config.limits.max_active = 4;
    fixture.config.limits.request_slots = 4;
    fixture.config.limits.pages = 64;
    fixture.config.limits.snapshots = 16;
    fixture.config.prepared_sequence_tokens = 4096;
    fixture.config.limits.max_sequence_tokens = 4096;
    fixture.config.limits.prefill_chunk_size = 64;
    fixture.config.max_new_tokens = 64;
    fixture.config.sampling_defaults.top_k = -1;
    fixture.config.contract.frontend.assistant_marker = "<|im_start|>assistant\n".into();
    for graph in &mut fixture.config.contract.graphs {
        graph.inputs.retain(|binding| {
            !matches!(
                binding.source,
                crate::model::contract::ValueSource::ImageFeatureIndex
                    | crate::model::contract::ValueSource::ImageFeatureSlot
            )
        });
    }
    (fixture, reply_token)
}

struct DisaggNode {
    addr: SocketAddr,
    url: String,
    model: Arc<ModelRuntime>,
    state: Arc<crate::server::HttpState>,
    counters: Arc<StepCounters>,
    shutdown_tx: Option<oneshot::Sender<()>>,
    server_task: tokio::task::JoinHandle<()>,
}

impl DisaggNode {
    async fn stop(mut self) {
        if let Some(tx) = self.shutdown_tx.take() {
            let _ = tx.send(());
        }
        let _ = tokio::time::timeout(Duration::from_secs(5), self.server_task).await;
        self.model.close();
    }
}

struct NodeOptions {
    socket: Option<std::path::PathBuf>,
    gpu_byte: u8,
    offload_identity: [u8; 32],
    compression: crate::offload::KvCompression,
    api_key: Option<String>,
}

fn connect_pooled_store(
    socket: &std::path::Path,
    gpu_byte: u8,
    offload_identity: [u8; 32],
    compression: crate::offload::KvCompression,
) -> (Box<dyn flare_selene::HostStore>, OffloadScopeMeta) {
    let geo = vec![selene_geometry(64, &[("k", 4096)], 4096)];
    let layout = Layout::new(&geo).unwrap();
    let fp = fingerprint(&geo);
    let scope = Scope {
        model_identity: offload_identity,
        layout_fingerprint: fp,
        geometry: Geometry {
            page_tokens: 64,
            ranks: vec![RankPlanes {
                plane_bytes: vec![4096],
                row_bytes: 4096,
            }],
            page_record_bytes: layout.page_record_bytes,
            row_record_bytes: layout.row_record_bytes,
        },
    };
    let (copier, _gpu) = SimulatedGpu::shared(&geo).unwrap();
    let (local_transfers, _) = SimulatedGpu::shared_mapped(&geo).unwrap();
    let intake = flare_selene::offload::intake_slots(&layout, 1);
    let slab = SlabPool::new(layout.page_record_bytes, intake + 4, intake).unwrap();
    let local = MemoryStore::new(offload_identity, slab, local_transfers).unwrap();
    let config = PoolConfig {
        address: PoolAddress::Unix(socket.to_path_buf()),
        ca: None,
        cert: None,
        key: None,
        token_file: None,
        scope,
        gpu_uuids: vec![[gpu_byte; 16]],
        export_slots: 2,
        claim_slots: 16,
        registration_context: 0,
        approve: None,
    };
    let store =
        PooledStore::connect(local, config, copier, Arc::new(IdentityRegistrar)).unwrap();
    let deadline = Instant::now() + Duration::from_secs(5);
    while store.pool().status() != PoolStatus::Ready {
        assert!(Instant::now() < deadline, "timed out waiting for PooledStore readiness");
        std::thread::sleep(Duration::from_millis(10));
    }
    let meta = OffloadScopeMeta {
        offload_identity,
        layout_fingerprint: fp,
        compression,
    };
    (Box::new(store), meta)
}

async fn spawn_disagg_node(
    opts: NodeOptions,
    prefill_servers: &[String],
    policy: HandoffPolicy,
    prefill_api_key: Option<String>,
) -> std::result::Result<DisaggNode, Error> {
    let (mut fixture, reply_token) = disagg_fixture();
    let eos = fixture.config.eos_token_ids[0];
    let frontend = Arc::new(fixture.frontend);
    let delimiters =
        crate::model::reasoning_delimiter_tokens(&frontend, &fixture.config.contract.frontend)
            .unwrap();
    let grammar = crate::grammar::GrammarCompiler::new(
        frontend.tokenizer(),
        fixture.config.contract.vocabulary,
        &fixture.config.eos_token_ids,
        &delimiters,
    )
    .unwrap();
    fixture
        .config
        .contract
        .graphs
        .retain(|g| g.kind != crate::model::contract::GraphOperation::Speculative);
    let mut manifest = crate::model::testing::manifest(&fixture.config);
    for (idx, graph) in manifest.graphs.iter_mut().enumerate() {
        graph.handle = idx + 1;
    }
    let capabilities = Arc::new(
        crate::model::CoreCapabilities::from_contract(&fixture.config.contract, &manifest)
            .unwrap(),
    );
    let counters = Arc::new(StepCounters::default());
    let exec_counters = Arc::clone(&counters);
    let slots_count = fixture.config.limits.request_slots;
    let store_socket = opts.socket.clone();
    let gpu_byte = opts.gpu_byte;
    let offload_id = opts.offload_identity;
    let compression = opts.compression;

    let model = Arc::new(
        ModelRuntime::start_with_executor_and_store(
            manifest,
            fixture.config,
            16,
            128,
            Arc::clone(&frontend),
            Default::default(),
            Default::default(),
            move |manifest| {
                let (store, meta) = match store_socket {
                    Some(sock) => {
                        let (s, m) = connect_pooled_store(&sock, gpu_byte, offload_id, compression);
                        (Some(s), Some(m))
                    }
                    None => (None, None),
                };
                Ok((
                    DisaggExecutor {
                        manifest,
                        next_fence: 0,
                        pending: VecDeque::new(),
                        slots: vec![(0, 0, 0, 0); slots_count],
                        eos,
                        reply_token,
                        counters: exec_counters,
                    },
                    store,
                    meta,
                ))
            },
        )
        .map_err(|f| f.message)?,
    );

    let prefill_pool = std::sync::OnceLock::new();
    if !prefill_servers.is_empty() {
        match PrefillPool::connect(
            Arc::clone(&model),
            prefill_servers,
            policy,
            flare_selene::shared::DEFAULT_HANDOFF_LEASE_MS,
            prefill_api_key,
            1024 * 1024,
        )
        .await
        {
            Ok(pool) => {
                let _ = prefill_pool.set(Arc::new(pool));
            }
            Err(err) => {
                model.close();
                return Err(err);
            }
        }
    }

    let served_names = vec!["test-model".to_owned()];
    let response_model =
        crate::server::models::response_name(model.config(), &served_names).to_owned();
    let state = Arc::new(crate::server::HttpState {
        first_response: Arc::new(crate::server::latency::FirstResponseSamples::default()),
        log_to_stderr: false,
        runtime: crate::server::ServingRuntime::Text {
            model: Arc::clone(&model),
            grammar: Some(Arc::new(grammar)),
        },
        capabilities,
        frontend,
        images: None,
        frontend_slots: Arc::new(tokio::sync::Semaphore::new(4)),
        ingress_slots: Arc::new(tokio::sync::Semaphore::new(64)),
        websockets: Arc::default(),
        max_body_bytes: 1024 * 1024,
        frontend_capacity: 4,
        ingress_capacity: 64,
        run: crate::server::run_id(),
        ids: Default::default(),
        api_key: opts.api_key,
        allowed_origins: Vec::new(),
        videos: None,
        voice_store: None,
        responses: Arc::new(crate::server::responses::ResponseStore::default()),
        continuations: Arc::new(ContinuationStore::default()),
        request_priority: false,
        served_names: served_names.clone(),
        thinking_token_budget: None,
        context_hint: String::new(),
        capacity_hint: String::new(),
        response_model,
        started: Instant::now(),
        generated: Default::default(),
        accepting: Mutex::new(true),
        sleep_paused_admission: AtomicBool::new(false),
        sleep_draining: AtomicBool::new(false),
        sleep_on_idle: None,
        sleep_on_idle_level: crate::execution::IdleSleepLevel::Auto,
        wake_on_request: false,
        last_activity_ms: std::sync::atomic::AtomicU64::new(0),
        shutdown_tx: tokio::sync::watch::channel(false).0,
        admin_lock: Arc::new(tokio::sync::Mutex::new(())),
        in_flight_wake: Mutex::new(None),
        chat_prefixes: Mutex::new(crate::server::http::ChatPrefixCache::default()),
        prefill_pool,
    });
    let app = router(Arc::clone(&state), &served_names, 1024 * 1024);
    let tcp = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = tcp.local_addr().unwrap();
    let listener = crate::server::listener::HttpListener::with_limits(tcp, false, 64);
    let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
    let server_task = tokio::spawn(async move {
        let _ = crate::server::listener::serve_http(listener, app, async {
            let _ = shutdown_rx.await;
        })
        .await;
    });
    Ok(DisaggNode {
        addr,
        url: format!("http://{addr}"),
        model,
        state,
        counters,
        shutdown_tx: Some(shutdown_tx),
        server_task,
    })
}

async fn http_request(
    addr: SocketAddr,
    method: &str,
    path: &str,
    extra_headers: &[(&str, &str)],
    body: Option<&str>,
) -> (StatusCode, String) {
    let mut stream = tokio::net::TcpStream::connect(addr).await.unwrap();
    let payload = body.unwrap_or("");
    let mut req = format!("{method} {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n");
    for (name, value) in extra_headers {
        req.push_str(&format!("{name}: {value}\r\n"));
    }
    if body.is_some() {
        req.push_str("Content-Type: application/json\r\n");
        req.push_str(&format!("Content-Length: {}\r\n", payload.len()));
    }
    req.push_str("\r\n");
    req.push_str(payload);
    stream.write_all(req.as_bytes()).await.unwrap();
    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).await.unwrap();
    let split = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .expect("HTTP header separator");
    let header = std::str::from_utf8(&raw[..split]).unwrap();
    let status_code: u16 = header
        .lines()
        .next()
        .unwrap()
        .split_whitespace()
        .nth(1)
        .unwrap()
        .parse()
        .unwrap();
    let body_bytes = &raw[split + 4..];
    let body_str = if header.to_ascii_lowercase().contains("transfer-encoding: chunked") {
        decode_chunked(body_bytes)
    } else {
        String::from_utf8_lossy(body_bytes).into_owned()
    };
    (StatusCode::from_u16(status_code).unwrap(), body_str)
}

fn decode_chunked(mut bytes: &[u8]) -> String {
    let mut out = Vec::new();
    loop {
        let Some(pos) = bytes.windows(2).position(|w| w == b"\r\n") else {
            break;
        };
        let size_str = std::str::from_utf8(&bytes[..pos])
            .unwrap()
            .split(';')
            .next()
            .unwrap()
            .trim();
        let size = usize::from_str_radix(size_str, 16).unwrap_or(0);
        bytes = &bytes[pos + 2..];
        if size == 0 {
            break;
        }
        let take = size.min(bytes.len());
        out.extend_from_slice(&bytes[..take]);
        bytes = &bytes[take.min(bytes.len())..];
        if bytes.starts_with(b"\r\n") {
            bytes = &bytes[2..];
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn disagg_startup_scope_validation_fails_closed() {
    let manager = selene_manager::testing::Manager::start();
    let shared_offload = [0x11u8; 32];

    // 1. Prefill server with API key and valid Selene pool.
    let prefill = spawn_disagg_node(
        NodeOptions {
            socket: Some(manager.config.socket.clone()),
            gpu_byte: 1,
            offload_identity: shared_offload,
            compression: crate::offload::KvCompression::Off,
            api_key: Some("secret-prefill-key".to_owned()),
        },
        &[],
        HandoffPolicy::Fallback,
        None,
    )
    .await
    .unwrap();

    // Missing API key fails GetPrefillScope closed.
    let missing_auth = spawn_disagg_node(
        NodeOptions {
            socket: Some(manager.config.socket.clone()),
            gpu_byte: 2,
            offload_identity: shared_offload,
            compression: crate::offload::KvCompression::Off,
            api_key: None,
        },
        std::slice::from_ref(&prefill.url),
        HandoffPolicy::Fallback,
        None,
    )
    .await;
    assert!(missing_auth.is_err(), "missing bearer key must fail startup closed");

    // Mismatched offload_identity / Selene scope_id fails closed.
    let wrong_offload = spawn_disagg_node(
        NodeOptions {
            socket: Some(manager.config.socket.clone()),
            gpu_byte: 3,
            offload_identity: [0x99u8; 32],
            compression: crate::offload::KvCompression::Off,
            api_key: None,
        },
        std::slice::from_ref(&prefill.url),
        HandoffPolicy::Fallback,
        Some("secret-prefill-key".to_owned()),
    )
    .await;
    assert!(wrong_offload.is_err(), "mismatched offload_identity must fail startup closed");

    // Non-off compression on Decode fails closed.
    let compressed_decode = spawn_disagg_node(
        NodeOptions {
            socket: Some(manager.config.socket.clone()),
            gpu_byte: 4,
            offload_identity: shared_offload,
            compression: crate::offload::KvCompression::Cpu,
            api_key: None,
        },
        std::slice::from_ref(&prefill.url),
        HandoffPolicy::Fallback,
        Some("secret-prefill-key".to_owned()),
    )
    .await;
    assert!(compressed_decode.is_err(), "compressed Decode must fail startup closed");

    // Unattached Selene on Decode fails closed.
    let no_selene = spawn_disagg_node(
        NodeOptions {
            socket: None,
            gpu_byte: 5,
            offload_identity: shared_offload,
            compression: crate::offload::KvCompression::Off,
            api_key: None,
        },
        std::slice::from_ref(&prefill.url),
        HandoffPolicy::Fallback,
        Some("secret-prefill-key".to_owned()),
    )
    .await;
    assert!(no_selene.is_err(), "Decode without Selene must fail startup closed");

    // Matching scope + valid API key succeeds, and /v1/model/info reports Selene scope.
    let decode = spawn_disagg_node(
        NodeOptions {
            socket: Some(manager.config.socket.clone()),
            gpu_byte: 6,
            offload_identity: shared_offload,
            compression: crate::offload::KvCompression::Off,
            api_key: None,
        },
        std::slice::from_ref(&prefill.url),
        HandoffPolicy::Strict,
        Some("secret-prefill-key".to_owned()),
    )
    .await
    .unwrap();

    let (status, info_body) = http_request(decode.addr, "GET", "/v1/model/info", &[], None).await;
    assert_eq!(status, StatusCode::OK);
    let info: Value = serde_json::from_str(&info_body).unwrap();
    let selene = &info["data"][0]["flare"]["selene"];
    assert_eq!(selene["attached"], true);
    assert_eq!(selene["ready"], true);
    assert_eq!(selene["compression"], "off");
    assert!(selene["scope_id"].as_str().is_some_and(|s| s.len() == 64));

    // Compressed Prefill server is also rejected at Decode startup.
    let compressed_prefill = spawn_disagg_node(
        NodeOptions {
            socket: Some(manager.config.socket.clone()),
            gpu_byte: 7,
            offload_identity: shared_offload,
            compression: crate::offload::KvCompression::Cpu,
            api_key: None,
        },
        &[],
        HandoffPolicy::Fallback,
        None,
    )
    .await
    .unwrap();
    let rejected_p = spawn_disagg_node(
        NodeOptions {
            socket: Some(manager.config.socket.clone()),
            gpu_byte: 8,
            offload_identity: shared_offload,
            compression: crate::offload::KvCompression::Off,
            api_key: None,
        },
        std::slice::from_ref(&compressed_prefill.url),
        HandoffPolicy::Fallback,
        None,
    )
    .await;
    assert!(rejected_p.is_err(), "compressed Prefill must fail startup closed");

    decode.stop().await;
    compressed_prefill.stop().await;
    prefill.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn disagg_end_to_end_http_ws_and_grpc_protocols() {
    let manager = selene_manager::testing::Manager::start();
    let shared_offload = [0x22u8; 32];

    let prefill = spawn_disagg_node(
        NodeOptions {
            socket: Some(manager.config.socket.clone()),
            gpu_byte: 1,
            offload_identity: shared_offload,
            compression: crate::offload::KvCompression::Off,
            api_key: None,
        },
        &[],
        HandoffPolicy::Fallback,
        None,
    )
    .await
    .unwrap();

    let decode = spawn_disagg_node(
        NodeOptions {
            socket: Some(manager.config.socket.clone()),
            gpu_byte: 2,
            offload_identity: shared_offload,
            compression: crate::offload::KvCompression::Off,
            api_key: None,
        },
        std::slice::from_ref(&prefill.url),
        HandoffPolicy::Strict,
        None,
    )
    .await
    .unwrap();

    // 1. Short 0-page (< 64 tokens) Chat Completions JSON + n=2 deduplication.
    let chat_body = json!({
        "model": "test-model",
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 2,
        "n": 2
    })
    .to_string();
    let (status, resp) = http_request(
        decode.addr,
        "POST",
        "/v1/chat/completions",
        &[],
        Some(&chat_body),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "chat n=2 failed: {resp}");
    let v: Value = serde_json::from_str(&resp).unwrap();
    assert_eq!(v["choices"].as_array().unwrap().len(), 2);
    assert_eq!(v["choices"][0]["message"]["content"], "X");
    assert_eq!(decode.counters.prefill(), 0, "Decode must run 0 prefill steps");
    assert!(prefill.counters.prefill() >= 1);
    assert!(prefill.counters.snapshot() >= 1);
    assert_eq!(prefill.counters.decode(), 0, "Prefill must run 0 decode steps");
    assert_eq!(prefill.counters.resume(), 0, "Prefill must run 0 resume steps");

    // 2. Identical prompt again hits Decode local GPU cache without calling Prefill.
    let p_prefills_before = prefill.counters.prefill();
    let chat_sse = json!({
        "model": "test-model",
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 2,
        "stream": true
    })
    .to_string();
    let (status, sse_body) = http_request(
        decode.addr,
        "POST",
        "/v1/chat/completions",
        &[],
        Some(&chat_sse),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "chat SSE failed: {sse_body}");
    assert!(sse_body.contains("data: [DONE]"), "{sse_body}");
    assert_eq!(
        prefill.counters.prefill(),
        p_prefills_before,
        "GPU-resident prompt on Decode must skip Prefill"
    );

    // 3. /v1/completions: raw string, token-ID array, and batched prompt array.
    let cmpl_raw = json!({
        "model": "test-model",
        "prompt": "raw completion prompt for disagg handoff",
        "max_tokens": 2
    })
    .to_string();
    let (status, body) =
        http_request(decode.addr, "POST", "/v1/completions", &[], Some(&cmpl_raw)).await;
    assert_eq!(status, StatusCode::OK, "raw completions failed: {body}");

    let cmpl_ids = json!({
        "model": "test-model",
        "prompt": [10, 11, 12, 13, 14, 15],
        "max_tokens": 2
    })
    .to_string();
    let (status, body) =
        http_request(decode.addr, "POST", "/v1/completions", &[], Some(&cmpl_ids)).await;
    assert_eq!(status, StatusCode::OK, "token-id completions failed: {body}");

    let cmpl_batch = json!({
        "model": "test-model",
        "prompt": ["batch prompt alpha", "batch prompt beta"],
        "max_tokens": 2
    })
    .to_string();
    let (status, body) =
        http_request(decode.addr, "POST", "/v1/completions", &[], Some(&cmpl_batch)).await;
    assert_eq!(status, StatusCode::OK, "batched completions failed: {body}");
    let v: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(v["choices"].as_array().unwrap().len(), 2);

    // 4. /v1/responses multi-turn (store: true + previous_response_id, > page_tokens).
    let long_turn1 = "multi-turn system context ".repeat(5);
    let resp1_body = json!({
        "model": "test-model",
        "input": long_turn1,
        "max_output_tokens": 2,
        "store": true
    })
    .to_string();
    let (status, body) =
        http_request(decode.addr, "POST", "/v1/responses", &[], Some(&resp1_body)).await;
    assert_eq!(status, StatusCode::OK, "responses turn 1 failed: {body}");
    let r1: Value = serde_json::from_str(&body).unwrap();
    let r1_id = r1["id"].as_str().unwrap().to_owned();

    let resp2_body = json!({
        "model": "test-model",
        "previous_response_id": r1_id,
        "input": "follow-up question extending the stored conversation ".repeat(3),
        "max_output_tokens": 2,
        "store": true
    })
    .to_string();
    let (status, body) =
        http_request(decode.addr, "POST", "/v1/responses", &[], Some(&resp2_body)).await;
    assert_eq!(status, StatusCode::OK, "responses turn 2 failed: {body}");

    // 5. WebSocket GET /v1/responses.
    let ws_url = format!("ws://{}/v1/responses", decode.addr);
    let (mut ws, _) = tokio_tungstenite::connect_async(&ws_url).await.unwrap();
    ws.send(WsMessage::Text(
        json!({
            "type": "response.create",
            "model": "test-model",
            "input": "websocket disaggregated turn",
            "max_output_tokens": 2
        })
        .to_string()
        .into(),
    ))
    .await
    .unwrap();
    let mut saw_completed = false;
    while let Some(Ok(msg)) = ws.next().await {
        if let WsMessage::Text(txt) = msg {
            let ev: Value = serde_json::from_str(&txt).unwrap();
            if ev["type"] == "response.completed" {
                saw_completed = true;
                break;
            }
        }
    }
    assert!(saw_completed, "WebSocket /v1/responses did not complete");
    let _ = ws.close(None).await;

    // 6. Anthropic /v1/messages.
    let msg_body = json!({
        "model": "test-model",
        "max_tokens": 2,
        "messages": [{"role": "user", "content": "anthropic messages disaggregated request"}]
    })
    .to_string();
    let (status, body) = http_request(
        decode.addr,
        "POST",
        "/v1/messages",
        &[("anthropic-version", "2023-06-01")],
        Some(&msg_body),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "anthropic messages failed: {body}");

    // 7. gRPC ContinuationService: CreateContinuation(prefill=true), Append, and Session StartTurn.
    let channel = Endpoint::from_shared(decode.url.clone())
        .unwrap()
        .connect()
        .await
        .unwrap();
    let mut grpc = ContinuationServiceClient::new(channel);
    let d_restore_before_create = decode.counters.restore();
    let d_prefill_before_create = decode.counters.prefill();
    let created = grpc
        .create_continuation(CreateContinuationRequest {
            messages: vec![ConversationMessage {
                role: Role::User as i32,
                parts: vec![MessagePart {
                    part: Some(message_part::Part::Text(
                        "continuation prefill anchor delegated to prefill server ".repeat(3),
                    )),
                }],
                ..Default::default()
            }],
            prefill: true,
            ..Default::default()
        })
        .await
        .unwrap()
        .into_inner();
    assert!(created.consumed_tokens > 0);
    assert_eq!(
        decode.counters.prefill(),
        d_prefill_before_create,
        "CreateContinuation(prefill=true) must not prefill on Decode"
    );
    assert_eq!(
        decode.counters.restore(),
        d_restore_before_create,
        "CreateContinuation(prefill=true) must run zero GPU work on Decode"
    );

    // Streaming Append delegated directly to Prefill.
    let append_stream = futures_util::stream::iter(vec![
        AppendRequest {
            payload: Some(append_request::Payload::Header(AppendHeader {
                parent_continuation_id: created.continuation_id.clone(),
                role: Role::User as i32,
                ..Default::default()
            })),
        },
        AppendRequest {
            payload: Some(append_request::Payload::Chunk(AppendChunk {
                text: "appended delta message for continuation ".repeat(2),
                flush_prefill: true,
            })),
        },
    ]);
    let appended = grpc.append(append_stream).await.unwrap().into_inner();
    let appended_id = appended.continuation.unwrap().continuation_id;
    assert!(appended.prompt_tokens > created.consumed_tokens);

    // Bidirectional Session: StartTurn (cached) + ephemeral fork + CancelTurn.
    let (tx, mut rx) = tokio::sync::mpsc::channel::<SessionClientEvent>(8);
    let inbound_stream = async_stream::stream! {
        while let Some(ev) = rx.recv().await {
            yield ev;
        }
    };
    let mut outbound = grpc.session(inbound_stream).await.unwrap().into_inner();

    // Cached turn extending appended continuation.
    tx.send(SessionClientEvent {
        event: Some(session_client_event::Event::Start(StartTurn {
            parent_continuation_id: appended_id.clone(),
            delta_messages: vec![ConversationMessage {
                role: Role::User as i32,
                parts: vec![MessagePart {
                    part: Some(message_part::Part::Text("session turn one".to_owned())),
                }],
                ..Default::default()
            }],
            max_output_tokens: Some(2),
            ..Default::default()
        })),
    })
    .await
    .unwrap();
    let mut saw_turn_done = false;
    while let Some(Ok(ev)) = outbound.next().await {
        if matches!(ev.event, Some(session_server_event::Event::Completed(_))) {
            saw_turn_done = true;
            break;
        }
    }
    assert!(saw_turn_done, "Session StartTurn did not complete");

    // Ephemeral worker fork (ephemeral_prefix_cache = true).
    tx.send(SessionClientEvent {
        event: Some(session_client_event::Event::Start(StartTurn {
            parent_continuation_id: appended_id.clone(),
            delta_messages: vec![ConversationMessage {
                role: Role::User as i32,
                parts: vec![MessagePart {
                    part: Some(message_part::Part::Text("ephemeral worker fork branch".to_owned())),
                }],
                ..Default::default()
            }],
            max_output_tokens: Some(2),
            ephemeral_prefix_cache: true,
            ..Default::default()
        })),
    })
    .await
    .unwrap();
    let mut saw_ephemeral_done = false;
    while let Some(Ok(ev)) = outbound.next().await {
        if matches!(ev.event, Some(session_server_event::Event::Completed(_))) {
            saw_ephemeral_done = true;
            break;
        }
    }
    assert!(saw_ephemeral_done, "Ephemeral Session StartTurn did not complete");

    // Send CancelTurn cleanly before closing.
    let _ = tx
        .send(SessionClientEvent {
            event: Some(session_client_event::Event::Cancel(CancelTurn {})),
        })
        .await;
    drop(tx);

    // Final cross-protocol invariant assertions:
    // Decode executed ZERO prefills across every single HTTP, WS, and gRPC protocol;
    // Prefill executed ZERO decodes/resumes.
    assert_eq!(
        decode.counters.prefill(),
        0,
        "Decode must have executed 0 prefill steps across all protocols"
    );
    assert!(decode.counters.restore() >= 7);
    assert!(decode.counters.resume() >= 7);
    assert_eq!(prefill.counters.decode(), 0);
    assert_eq!(prefill.counters.resume(), 0);

    let d_metrics = decode.model.metrics().render();
    let p_metrics = prefill.model.metrics().render();
    assert!(
        p_metrics.contains("flare_handoff_prefill_total{outcome=\"ok\",ephemeral=\"false\"}"),
        "{p_metrics}"
    );
    assert!(
        p_metrics.contains("flare_handoff_prefill_total{outcome=\"ok\",ephemeral=\"true\"} 1"),
        "{p_metrics}"
    );
    assert!(
        d_metrics.contains("flare_handoff_rpc_seconds_count 13\n"),
        "{d_metrics}"
    );
    assert!(
        d_metrics.contains("flare_handoff_restore_total{outcome=\"hit\"} 11\n"),
        "{d_metrics}"
    );
    assert!(
        d_metrics.contains("flare_handoff_restore_total{outcome=\"gpu_resident\"} 2\n"),
        "{d_metrics}"
    );
    assert!(
        d_metrics.contains("flare_handoff_fallback_total{reason=\"rpc_failed\"} 0\n"),
        "{d_metrics}"
    );

    decode.stop().await;
    prefill.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn disagg_no_store_leaves_zero_retained_state_in_prefill_decode_and_selene() {
    let mut manager = selene_manager::testing::Manager::new();
    let metrics_probe = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let metrics_addr = metrics_probe.local_addr().unwrap();
    drop(metrics_probe);
    manager.config.metrics = Some(metrics_addr);
    manager.run();
    let shared_offload = [0x33u8; 32];

    let prefill = spawn_disagg_node(
        NodeOptions {
            socket: Some(manager.config.socket.clone()),
            gpu_byte: 1,
            offload_identity: shared_offload,
            compression: crate::offload::KvCompression::Off,
            api_key: None,
        },
        &[],
        HandoffPolicy::Fallback,
        None,
    )
    .await
    .unwrap();

    let decode = spawn_disagg_node(
        NodeOptions {
            socket: Some(manager.config.socket.clone()),
            gpu_byte: 2,
            offload_identity: shared_offload,
            compression: crate::offload::KvCompression::Off,
            api_key: None,
        },
        std::slice::from_ref(&prefill.url),
        HandoffPolicy::Strict,
        None,
    )
    .await
    .unwrap();

    let body = json!({
        "model": "test-model",
        "messages": [{"role": "user", "content": "private no-store prompt payload ".repeat(4)}],
        "max_tokens": 2
    })
    .to_string();
    let (status, resp) = http_request(
        decode.addr,
        "POST",
        "/v1/chat/completions",
        &[("Cache-Control", "no-store")],
        Some(&body),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "no-store chat failed: {resp}");
    assert_eq!(decode.counters.prefill(), 0, "no-store must still delegate prefill to P");
    assert_eq!(prefill.counters.decode(), 0);

    // Wait briefly for worker loop cleanup and Selene consume completion.
    let deadline = Instant::now() + Duration::from_secs(3);
    loop {
        let p_cached = prefill.model.metrics().snapshot(false).cached_pages;
        let d_cached = decode.model.metrics().snapshot(false).cached_pages;
        let (_, selene_metrics) = http_request(metrics_addr, "GET", "/metrics", &[], None).await;
        if p_cached == 0
            && d_cached == 0
            && selene_metrics.contains("selene_ephemeral_records 0\n")
            && selene_metrics.contains("selene_ephemeral_consumed_total 1\n")
        {
            break;
        }
        if Instant::now() >= deadline {
            panic!(
                "no-store left residual state: p_cached={p_cached}, d_cached={d_cached}\n{selene_metrics}"
            );
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }

    let p_prom = prefill.model.metrics().render();
    assert!(
        p_prom.contains("flare_handoff_prefill_total{outcome=\"ok\",ephemeral=\"true\"} 1"),
        "{p_prom}"
    );
    assert!(
        prefill.model.metrics().render().contains("flare_cached_checkpoints 0\n"),
        "Prefill must retain 0 checkpoints after no-store handoff"
    );
    assert!(
        decode.model.metrics().render().contains("flare_cached_checkpoints 0\n"),
        "Decode must retain 0 checkpoints after no-store handoff"
    );

    decode.stop().await;
    prefill.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn disagg_fault_injection_fallback_strict_and_multi_prefill_retry() {
    let manager = selene_manager::testing::Manager::start();
    let shared_offload = [0x44u8; 32];

    let prefill1 = spawn_disagg_node(
        NodeOptions {
            socket: Some(manager.config.socket.clone()),
            gpu_byte: 1,
            offload_identity: shared_offload,
            compression: crate::offload::KvCompression::Off,
            api_key: None,
        },
        &[],
        HandoffPolicy::Fallback,
        None,
    )
    .await
    .unwrap();
    let prefill2 = spawn_disagg_node(
        NodeOptions {
            socket: Some(manager.config.socket.clone()),
            gpu_byte: 2,
            offload_identity: shared_offload,
            compression: crate::offload::KvCompression::Off,
            api_key: None,
        },
        &[],
        HandoffPolicy::Fallback,
        None,
    )
    .await
    .unwrap();

    // 1. N=2 prefill pool: pause P1 so requests retry seamlessly onto P2 with 0 Decode prefills.
    let decode_n2 = spawn_disagg_node(
        NodeOptions {
            socket: Some(manager.config.socket.clone()),
            gpu_byte: 3,
            offload_identity: shared_offload,
            compression: crate::offload::KvCompression::Off,
            api_key: None,
        },
        &[prefill1.url.clone(), prefill2.url.clone()],
        HandoffPolicy::Strict,
        None,
    )
    .await
    .unwrap();
    *prefill1.state.accepting.lock().unwrap() = false;
    for i in 0..3 {
        let body = json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": format!("multi-prefill retry prompt {i}")}],
            "max_tokens": 2
        })
        .to_string();
        let (status, resp) =
            http_request(decode_n2.addr, "POST", "/v1/chat/completions", &[], Some(&body)).await;
        assert_eq!(status, StatusCode::OK, "N=2 retry request {i} failed: {resp}");
    }
    assert_eq!(decode_n2.counters.prefill(), 0);
    assert!(prefill2.counters.prefill() >= 3);
    decode_n2.stop().await;

    // 2. Fallback vs Strict when the sole Prefill server becomes unavailable.
    *prefill1.state.accepting.lock().unwrap() = true;
    let decode_fallback = spawn_disagg_node(
        NodeOptions {
            socket: Some(manager.config.socket.clone()),
            gpu_byte: 4,
            offload_identity: shared_offload,
            compression: crate::offload::KvCompression::Off,
            api_key: None,
        },
        std::slice::from_ref(&prefill1.url),
        HandoffPolicy::Fallback,
        None,
    )
    .await
    .unwrap();
    let decode_strict = spawn_disagg_node(
        NodeOptions {
            socket: Some(manager.config.socket.clone()),
            gpu_byte: 5,
            offload_identity: shared_offload,
            compression: crate::offload::KvCompression::Off,
            api_key: None,
        },
        std::slice::from_ref(&prefill1.url),
        HandoffPolicy::Strict,
        None,
    )
    .await
    .unwrap();

    // Stop P1 completely.
    prefill1.stop().await;

    let body = json!({
        "model": "test-model",
        "messages": [{"role": "user", "content": "prompt after prefill outage"}],
        "max_tokens": 2
    })
    .to_string();

    // Fallback policy runs local prefill on Decode and returns 200 OK.
    let (status_fb, resp_fb) = http_request(
        decode_fallback.addr,
        "POST",
        "/v1/chat/completions",
        &[],
        Some(&body),
    )
    .await;
    assert_eq!(status_fb, StatusCode::OK, "fallback must succeed locally: {resp_fb}");
    assert!(decode_fallback.counters.prefill() >= 1);
    let fb_prom = decode_fallback.model.metrics().render();
    assert!(
        fb_prom.contains("flare_handoff_fallback_total{reason=\"rpc_failed\"} 1"),
        "{fb_prom}"
    );
    assert!(
        fb_prom.contains("flare_handoff_restore_total{outcome=\"fallback\"} 1"),
        "{fb_prom}"
    );

    // Strict policy fails closed with 503 Service Unavailable and 0 Decode prefills.
    let (status_strict, _resp_strict) = http_request(
        decode_strict.addr,
        "POST",
        "/v1/chat/completions",
        &[],
        Some(&body),
    )
    .await;
    assert_eq!(status_strict, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(decode_strict.counters.prefill(), 0);
    let strict_prom = decode_strict.model.metrics().render();
    assert!(
        strict_prom.contains("flare_handoff_restore_total{outcome=\"strict_failed\"} 1"),
        "{strict_prom}"
    );

    decode_fallback.stop().await;
    decode_strict.stop().await;
    prefill2.stop().await;
}

fn make_raw_prompt(
    tokens: Vec<u32>,
    max_new_tokens: u32,
    prefix_handoff: Option<PrefixHandoff>,
) -> Prompt {
    let positions = (0..tokens.len() as i64).map(|p| [p, p, p]).collect();
    Prompt {
        tokens,
        message_boundaries: Vec::new(),
        data: crate::model::PromptData {
            positions,
            ..Default::default()
        },
        conditioned_inputs: Vec::new(),
        conditioning: Vec::new(),
        sampling: crate::model::SamplingParameters::default(),
        core_parameters: crate::model::CoreParameters::new(),
        max_new_tokens,
        reasoning_cut: None,
        stop_sequences: Vec::new(),
        stop_strings: Vec::new(),
        grammar: None,
        tml_guard: None,
        ignore_eos: false,
        service_tier: Default::default(),
        cache_salt: None,
        cache_write_policy: PrefixCacheWritePolicy::default(),
        logprobs: false,
        logprob_token_ids: Vec::new(),
        prompt_logprobs: false,
        prefill_only: false,
        preserve_message_anchor: false,
        defer_uneconomical_anchor: false,
        handoff_put: None,
        prefix_handoff,
        prederived_cache_salt: None,
        cohort: crate::execution::AdapterCohort::base(),
    }
}

fn selene_metric_value(metrics: &str, name: &str) -> u64 {
    metrics
        .lines()
        .find_map(|line| {
            let rest = line.strip_prefix(name)?;
            rest.strip_prefix(' ')?.trim().parse::<u64>().ok()
        })
        .unwrap_or(0)
}

async fn drain_generation(mut generation: Generation) {
    while let Some(event) = generation.events.recv().await {
        match event {
            GenerationEvent::Finished { .. } => return,
            GenerationEvent::Error(err) | GenerationEvent::AdmissionRejected(err) => {
                panic!("generation failed: {err}")
            }
            _ => {}
        }
    }
    panic!("generation stream closed before Finished");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn disagg_prefill_only_anchor_uses_unleased_put() {
    let mut manager = selene_manager::testing::Manager::new();
    let metrics_probe = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let metrics_addr = metrics_probe.local_addr().unwrap();
    drop(metrics_probe);
    manager.config.metrics = Some(metrics_addr);
    manager.run();
    let shared_offload = [0x55u8; 32];

    let prefill = spawn_disagg_node(
        NodeOptions {
            socket: Some(manager.config.socket.clone()),
            gpu_byte: 1,
            offload_identity: shared_offload,
            compression: crate::offload::KvCompression::Off,
            api_key: None,
        },
        &[],
        HandoffPolicy::Fallback,
        None,
    )
    .await
    .unwrap();

    let decode = spawn_disagg_node(
        NodeOptions {
            socket: Some(manager.config.socket.clone()),
            gpu_byte: 2,
            offload_identity: shared_offload,
            compression: crate::offload::KvCompression::Off,
            api_key: None,
        },
        std::slice::from_ref(&prefill.url),
        HandoffPolicy::Strict,
        None,
    )
    .await
    .unwrap();

    let channel = Endpoint::from_shared(decode.url.clone())
        .unwrap()
        .connect()
        .await
        .unwrap();
    let mut grpc = ContinuationServiceClient::new(channel);
    let created = grpc
        .create_continuation(CreateContinuationRequest {
            messages: vec![ConversationMessage {
                role: Role::User as i32,
                parts: vec![MessagePart {
                    part: Some(message_part::Part::Text(
                        "unleased prefill-only continuation anchor ".repeat(4),
                    )),
                }],
                ..Default::default()
            }],
            prefill: true,
            ..Default::default()
        })
        .await
        .unwrap()
        .into_inner();
    assert!(created.consumed_tokens > 0);
    assert_eq!(decode.counters.prefill(), 0);
    assert_eq!(decode.counters.restore(), 0);

    let (_, selene_metrics) = http_request(metrics_addr, "GET", "/metrics", &[], None).await;
    assert!(
        selene_metric_value(&selene_metrics, "selene_puts_total{outcome=\"ok\"}") >= 1,
        "{selene_metrics}"
    );
    assert_eq!(
        selene_metric_value(&selene_metrics, "selene_handoff_leases_active"),
        0,
        "prefill-only anchor must not hold a handoff lease:\n{selene_metrics}"
    );
    assert_eq!(
        selene_metric_value(&selene_metrics, "selene_handoff_leases_bytes"),
        0,
        "{selene_metrics}"
    );

    decode.stop().await;
    prefill.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn disagg_concurrent_handoff_waiters_increment_selene_lease_refcount() {
    let mut manager = selene_manager::testing::Manager::new();
    let metrics_probe = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let metrics_addr = metrics_probe.local_addr().unwrap();
    drop(metrics_probe);
    manager.config.metrics = Some(metrics_addr);
    manager.run();
    let shared_offload = [0x66u8; 32];

    let prefill = spawn_disagg_node(
        NodeOptions {
            socket: Some(manager.config.socket.clone()),
            gpu_byte: 1,
            offload_identity: shared_offload,
            compression: crate::offload::KvCompression::Off,
            api_key: None,
        },
        &[],
        HandoffPolicy::Fallback,
        None,
    )
    .await
    .unwrap();
    let decode1 = spawn_disagg_node(
        NodeOptions {
            socket: Some(manager.config.socket.clone()),
            gpu_byte: 2,
            offload_identity: shared_offload,
            compression: crate::offload::KvCompression::Off,
            api_key: None,
        },
        &[],
        HandoffPolicy::Strict,
        None,
    )
    .await
    .unwrap();
    let decode2 = spawn_disagg_node(
        NodeOptions {
            socket: Some(manager.config.socket.clone()),
            gpu_byte: 3,
            offload_identity: shared_offload,
            compression: crate::offload::KvCompression::Off,
            api_key: None,
        },
        &[],
        HandoffPolicy::Strict,
        None,
    )
    .await
    .unwrap();

    let tokens: Vec<u32> = (0..140).map(|i| 10 + (i % 40)).collect();
    let w1 = prefill
        .model
        .prefill_handoff(
            make_raw_prompt(tokens.clone(), 0, None),
            HandoffPut {
                lease_ms: 15_000,
                ephemeral: false,
            },
        )
        .unwrap();
    let w2 = prefill
        .model
        .prefill_handoff(
            make_raw_prompt(tokens.clone(), 0, None),
            HandoffPut {
                lease_ms: 15_000,
                ephemeral: false,
            },
        )
        .unwrap();
    let (r1, r2) = tokio::join!(w1.wait(), w2.wait());
    let stored1 = r1.unwrap();
    let stored2 = r2.unwrap();
    assert_eq!(stored1.key, stored2.key);
    assert_eq!(stored1.scope_id, stored2.scope_id);

    let (_, m0) = http_request(metrics_addr, "GET", "/metrics", &[], None).await;
    assert_eq!(selene_metric_value(&m0, "selene_handoff_leases_active"), 1, "{m0}");

    let handoff = PrefixHandoff {
        key: stored1.key,
        scope_id: stored1.scope_id,
        ephemeral: false,
        ephemeral_salt: None,
        strict: true,
    };

    // First consumer claims: lease refcount drops 2 -> 1 so the lease stays active.
    let gen1 = decode1
        .model
        .generate(make_raw_prompt(tokens.clone(), 2, Some(handoff.clone())))
        .unwrap();
    drain_generation(gen1).await;
    assert_eq!(decode1.counters.prefill(), 0);
    assert!(decode1.counters.restore() >= 1);
    tokio::time::sleep(Duration::from_millis(50)).await;
    let (_, m1) = http_request(metrics_addr, "GET", "/metrics", &[], None).await;
    assert_eq!(
        selene_metric_value(&m1, "selene_handoff_leases_active"),
        1,
        "first claim must leave lease active for second concurrent consumer:\n{m1}"
    );

    // Second consumer claims: final refcount drops 1 -> 0.
    let gen2 = decode2
        .model
        .generate(make_raw_prompt(tokens, 2, Some(handoff)))
        .unwrap();
    drain_generation(gen2).await;
    assert_eq!(decode2.counters.prefill(), 0);
    assert!(decode2.counters.restore() >= 1);

    let deadline = Instant::now() + Duration::from_secs(3);
    loop {
        let (_, m2) = http_request(metrics_addr, "GET", "/metrics", &[], None).await;
        if selene_metric_value(&m2, "selene_handoff_leases_active") == 0
            && selene_metric_value(&m2, "selene_handoff_leases_bytes") == 0
        {
            break;
        }
        assert!(Instant::now() < deadline, "lease did not release after second claim:\n{m2}");
        tokio::time::sleep(Duration::from_millis(20)).await;
    }

    decode2.stop().await;
    decode1.stop().await;
    prefill.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn disagg_handoff_budget_cap_defers_and_retries_until_decode_claims() {
    // 128 KiB DRAM arena -> 80% handoff lease cap is 102_400 bytes.
    // Each 520-token prompt (8 pages + 1 row = 36 KiB payload) allocates a 64 KiB buddy block,
    // so the 1st leased handoff fits (64 KiB <= 102.4 KiB) while the 2nd hits Reason::Budget
    // (128 KiB > 102.4 KiB), defers via HandoffDeferred, and succeeds once Decode claims #1.
    let mut manager = selene_manager::testing::Manager::new();
    let metrics_probe = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let metrics_addr = metrics_probe.local_addr().unwrap();
    drop(metrics_probe);
    manager.config.memory = 128 * 1024;
    manager.config.metrics = Some(metrics_addr);
    manager.run();
    let shared_offload = [0x77u8; 32];

    let prefill = spawn_disagg_node(
        NodeOptions {
            socket: Some(manager.config.socket.clone()),
            gpu_byte: 1,
            offload_identity: shared_offload,
            compression: crate::offload::KvCompression::Off,
            api_key: None,
        },
        &[],
        HandoffPolicy::Fallback,
        None,
    )
    .await
    .unwrap();
    let decode = spawn_disagg_node(
        NodeOptions {
            socket: Some(manager.config.socket.clone()),
            gpu_byte: 2,
            offload_identity: shared_offload,
            compression: crate::offload::KvCompression::Off,
            api_key: None,
        },
        &[],
        HandoffPolicy::Strict,
        None,
    )
    .await
    .unwrap();

    let tokens_a: Vec<u32> = (0..520).map(|i| 10 + (i % 30)).collect();
    let tokens_b: Vec<u32> = (0..520).map(|i| 50 + (i % 30)).collect();

    let stored_a = prefill
        .model
        .prefill_handoff(
            make_raw_prompt(tokens_a.clone(), 0, None),
            HandoffPut {
                lease_ms: 15_000,
                ephemeral: false,
            },
        )
        .unwrap()
        .wait()
        .await
        .unwrap();

    let (_, m1) = http_request(metrics_addr, "GET", "/metrics", &[], None).await;
    assert_eq!(selene_metric_value(&m1, "selene_handoff_leases_active"), 1, "{m1}");
    assert!(
        selene_metric_value(&m1, "selene_handoff_leases_bytes") >= 65_536,
        "{m1}"
    );

    // Second leased handoff overflows the 80% cap and must defer/retry rather than failing.
    let prefill_model = Arc::clone(&prefill.model);
    let task_b = tokio::spawn(async move {
        prefill_model
            .prefill_handoff(
                make_raw_prompt(tokens_b, 0, None),
                HandoffPut {
                    lease_ms: 15_000,
                    ephemeral: false,
                },
            )
            .unwrap()
            .wait()
            .await
    });

    let budget_deadline = Instant::now() + Duration::from_secs(5);
    loop {
        let (_, m_budget) = http_request(metrics_addr, "GET", "/metrics", &[], None).await;
        if selene_metric_value(&m_budget, "selene_puts_total{outcome=\"budget\"}") >= 1 {
            break;
        }
        assert!(
            Instant::now() < budget_deadline,
            "expected Selene Budget refusal under 80% lease cap:\n{m_budget}"
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert!(
        !task_b.is_finished(),
        "overflowing handoff put must stay deferred/retrying rather than failing on Budget"
    );

    // Decode claims prompt A, releasing its lease so prompt B's retry succeeds.
    let gen_a = decode
        .model
        .generate(make_raw_prompt(
            tokens_a,
            2,
            Some(PrefixHandoff {
                key: stored_a.key,
                scope_id: stored_a.scope_id,
                ephemeral: false,
                ephemeral_salt: None,
                strict: true,
            }),
        ))
        .unwrap();
    drain_generation(gen_a).await;
    assert_eq!(decode.counters.prefill(), 0);
    assert!(decode.counters.restore() >= 1);

    let stored_b = tokio::time::timeout(Duration::from_secs(5), task_b)
        .await
        .expect("retrying handoff put timed out after lease freed")
        .expect("task_b panicked")
        .expect("retrying handoff put failed after lease freed");
    assert_eq!(stored_b.key.consumed_tokens, 520);

    let (_, m2) = http_request(metrics_addr, "GET", "/metrics", &[], None).await;
    assert_eq!(selene_metric_value(&m2, "selene_handoff_leases_active"), 1, "{m2}");
    let budget_refusals = selene_metric_value(&m2, "selene_puts_total{outcome=\"budget\"}");
    assert!(
        (1..=25).contains(&budget_refusals),
        "expected bounded backoff retries under 80% lease cap, got {budget_refusals}:\n{m2}"
    );

    decode.stop().await;
    prefill.stop().await;
}
