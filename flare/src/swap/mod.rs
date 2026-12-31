// SPDX-License-Identifier: Apache-2.0
//! Native multi-model catalogue hosting, alias-group routing, turn-based capacity scheduling,
//! CUDA VMM sleep/wake child supervision, and scheduler observability.
//!
//! `flare::swap` coordinates multiple single-core `flare run` workers (or attached HTTP endpoints)
//! sharing one or more GPUs without modifying single-core execution inside `flare-helios`.
//! Inactive workers release unpinned device memory via `POST /v1/sleep` (`level=1` or `level=2`)
//! and resume on demand via `POST /v1/wake_up`, falling back to clean process teardown and cold
//! respawn when VMM sleep is unsupported or unavailable.

pub mod alias_group;
pub mod capacity;
pub mod config;
pub mod observability;
pub mod server;
pub mod sim;
pub mod timings;
pub mod turns;
pub mod worker;

pub use alias_group::{AliasGroupRouter, RouteDecision};
pub use capacity::CapacityPlanner;
pub use config::{
    AliasBalance, AliasGroupConfig, AliasMemberLimits, ApiKeyEntry, DisruptionMode, ListenConfig,
    ModelEntry, PersonGuardConfig, PreemptConfig, SchedulerConfig, SchedulerPolicy, SleepPolicy,
    SwapCatalogue,
};
pub use observability::{SwapMetrics, WorkerSnapshot};
pub use server::{SwapServer, SwapServerHandle};
pub use timings::{ResponseTimings, SseTimingsScanner};
pub use turns::{
    FifoScheduler, LearnedState, ModelReport, NotLoadedError, PairReport, RequestId,
    SchedulerAction, SchedulerReport, SwapScheduler, TurnsScheduler, WaitError, WaitReason,
    WorkerRuntimeState,
};
pub use worker::{FlareWorkerManager, WorkerBackend};
