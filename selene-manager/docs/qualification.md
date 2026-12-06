# Qualification

The `selene` and `selene-manager` tests cover store rules at unit level, races and fencing with a scripted
wire client, and happy paths with the real client and manager. Real processes
cover SIGKILL. GPU integration tests are in Helios.

## Test ladder

Each rung uses the real component below it and adds one class of risk. All of them run on a
Linux CPU host against a real manager; the pool tests drive it with a minimal wire-level
client (`tests/support/pool.rs`) and never model the manager's state machine.

`tests/` paths in this document are relative to `selene-manager/`. The `selene` crate has unit
tests only: `selene/tests/` holds record fixtures and no test targets.

| Suite | What it proves |
|---|---|
| Unit (`selene/src/**`, `selene-manager/src/**`) | Modules in isolation: the index and chain walks, window planning, configuration, the record format, the arena, the disk worker, the store's admission and eviction rules, the data-channel modules, and the store-claim completion order. |
| `tests/pool_l0.rs` | Hello, sessions and supersede, notices, content keys, live resync, lookup, recovery readiness, limits, shutdown drain. |
| `tests/pool_claims.rs` | Claims between instances: retained and streamed copies byte for byte through the shared staging region, every refusal, timeouts, races, fencing and quarantine, Goodbye, stream blips, process replacement, and a real peer process that is killed or hung. |
| `tests/pool_store.rs` | Put into the manager's store and claims on its records: persisted checksums, recovered NVMe records, damage at rest, a requester whose stream drops, put cancel and fence. |
| `tests/pool_net.rs` | The network listener: sessions without shared memory, level-5 candidates, refusal of shared windows, TLS declared and RDMA withheld, the startup warnings and the refusal of RDMA with TLS. |
| `tests/pool_channel.rs` | Instances on other hosts: a chain put and restored over TCP byte for byte (mid-record starts, persisted checksums), an instance that never connects, dies mid-window or mid-fill, a released claim, a lost session, corrupt and cancelled puts, no listener; with the `rdma` feature the same over RDMA on a queue pair per transfer. |
| `tests/pool_relay.rs` | Relay faults between instances that share no memory with the manager: a source or a requester that dies mid-relay, a stalled source leg, a source that never connects, a source whose session is lost; every case ends with nothing quarantined and the same record relayable again. |
| `tests/client.rs`, `tests/client/` | Real client and manager: shared-memory, TCP, TLS and RDMA restores, restart, relay, multi-rank copies and faults, local retention and the opt-in shutdown drain. |
| `tests/builder.rs`, `tests/offload.rs` | Instance startup against the real manager: a registration plan over budget registers nothing and fails startup, an absent manager fails startup before readiness, and registrations are released when a peer rejects the pool and kept through attachment and store drain. |
| `tests/rank_processes.rs` | SIGKILL during a multi-rank copy: quarantine until process exit, and peer drain after rank zero dies. The ranks are processes of the `rank_node` example in `selene/examples/`. |
| `tests/l0.rs` | The store engine through the pool protocol: chain durability, crash and recovery, streaming and oversize records, budget and cancel, directory modes, failed-start cleanup, signal handling, and kill/restart. |

## Running

Run from the Flare repository root, once for each of the two crates, `selene` and `selene-manager`.

```sh
for crate in selene selene-manager; do
  cargo test --manifest-path $crate/Cargo.toml --release --locked --features test-support --target-dir flare-cli/target
  cargo test --manifest-path $crate/Cargo.toml --release --locked --features test-support,rdma --target-dir flare-cli/target
  cargo fmt --manifest-path $crate/Cargo.toml -- --check
  cargo clippy --manifest-path $crate/Cargo.toml --all-targets --features test-support --locked -- -D warnings
done
```

The test runs of both crates must share one target directory, with `selene` tested first:
`tests/rank_processes.rs` starts `<target-dir>/release/examples/rank_node`, which only the
`selene` test build produces. The builds need `protoc` on `PATH`. To run one target, append
`--test NAME` to the `selene-manager` command, where `NAME` is the file stem, for example
`--test pool_l0`.

The instance disk-tier tests create their record directories under `FLARE_OFFLOAD_TEST_DIR`, or
the system temporary directory when it is unset, and skip when that file system refuses direct
I/O; set it to a disposable directory on a local NVMe file system. Managers started by the tests
place their sockets and record roots under the system temporary directory (`TMPDIR`). The tests
that start managers need room in `/dev/shm`; in a container pass
`--shm-size=4g`. The `rdma` feature needs libibverbs and a CMake toolchain at build time (see
[`Dockerfile.rdma`](../Dockerfile.rdma)), and its tests need an RDMA device with an active port;
Soft-RoCE suffices (see [RDMA](network-operations.md#rdma-experimental)). RDMA is experimental and
is not a correctness gate.

## Two-host data-channel qualification (TCP and TLS)

The automated suites above exercise `DATA_CHANNEL` over loopback only. Qualifying a real
two-host deployment verifies the routed control listener (`--listen`), the data listener
(`--listen-data`), certificate and mode enforcement, cross-host peer relay and manager-store
transfers, and window reclamation after network or process faults.

### Topology and prerequisites

Use two separate Linux hosts connected over a routed network (never loopback):

- **Host A (manager and local peer)**: runs `selene` with a local NVMe `--root` supporting
  `O_DIRECT` and `io_uring`, `--listen`, `--listen-data`, and `--metrics`, plus a local `flare run`
  instance attached over the manager's Unix socket (`--prefix-cache-pool unix:PATH`).
- **Host B (remote instance)**: runs `flare run` with `--prefix-cache-pool` pointing at Host A
  over the network and `--prefix-cache-disk-limit 0` so Host B's local disk tier is disabled even
  if its host configuration sets `paths.prefix_cache`. With local disk disabled, Host B's DRAM
  feeds the pool manager directly on shutdown drain and a restarted Host B cannot satisfy a
  prefix hit from local disk.

Both hosts must run the same `flare` and `selene` build, serve the same prepared model core and
tensor-parallel width (so scope identities match), and use the same `--lossless-kv-compression`
setting. Allow TCP from Host B to Host A on both the control port (for example `9200`) and the
data port (for example `9201`), and bind `--metrics` to an operator-only address (for example
`127.0.0.1:9100`). Both plain TCP and TLS transfers use the `stream` data-channel carrier
(`carrier="stream"`). Each Flare instance opens one pool session (`selene_pool_sessions 2` with
Host A's local instance and Host B's remote instance attached). See
[network-operations.md](network-operations.md) for address syntax and certificate setup,
[operating.md](operating.md#metrics) for metric definitions, and
[protocol section 7.5](../PROTOCOL.md#75-data-channel-other-hosts) for data-channel framing and
fencing rules.

Prepare six distinct multi-page prompts (`P1` through `P6`) that diverge from the very first KV
cache page so no earlier prompt cached in Host B's local DRAM can satisfy a later pool-restore
check. Each prompt must be long enough to span multiple KV cache pages and pass the remote
restore profitability threshold (long enough that a cold Host B restores `P1` from the pool with
`cached_tokens > 0` in Step 4). Send deterministic requests (`"temperature": 0`, `"max_tokens": 16`)
by replacing `MODEL` with the served model name and `<LONG_PREFIX>` with the prompt under test:

```sh
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"MODEL","temperature":0,"max_tokens":16,"messages":[{"role":"user","content":"<LONG_PREFIX>"}]}' \
  | jq '{cached: .usage.prompt_tokens_details.cached_tokens, text: .choices[0].message.content}'
```

Record baseline counters from `curl -s http://127.0.0.1:9100/metrics` on Host A before each phase
and again after each injected fault control.

### Phase 1: plain TCP (trusted network)

1. Start the manager on Host A:

   ```sh
   selene --name qual-tcp --socket /tmp/selene-qual-tcp.sock \
     --root /var/lib/selene-qual-tcp --memory 4G --nvme 16G --staging 1G \
     --listen 0.0.0.0:9200 --listen-data 0.0.0.0:9201 --metrics 127.0.0.1:9100
   ```

   Confirm stderr logs `selene: warning: network listening enabled on 0.0.0.0:9200 (plaintext, data on 0.0.0.0:9201)`
   and `/metrics` reports `selene_pool_ready 1` and `selene_pool_state 3`.

2. **Plaintext-mode negative controls**: run both checks on Host B before starting the valid
   Host B instance (so Host B's GPU and HTTP port are idle) and confirm each fails startup
   without opening a session (`selene_pool_sessions` remains `0`):

   - **TLS client against plaintext manager**: attempt to start `flare run` on Host B with
     `--prefix-cache-pool tls:HOST_A:9200`. Confirm startup fails without downgrading to
     plaintext, logging `cannot attach the configured prefix cache pool:` with the
     `remove --prefix-cache-pool` guidance (either immediately with
     `cannot verify the pool manager over TLS` on a TLS handshake error, or when the 30 s
     `STARTUP_WAIT` retry deadline expires).
   - **CA file without `tls:`**: attempt to start `flare run` on Host B with
     `--prefix-cache-pool HOST_A:9200 --prefix-cache-pool-ca /tmp/unused-ca.pem`. Because the
     pre-load `Reach prefix cache pool` step (`PoolOptions::reach`) succeeds against the
     plaintext manager, startup proceeds to pool attachment where `PoolClient::start` rejects the
     configuration with `a CA certificate applies to an encrypted network address` and opens no
     session.

3. Start the local instance on Host A and the remote instance on Host B:

   ```sh
   # Host A
   flare run CORE --host 127.0.0.1 --port 8000 \
     --prefix-cache-memory 4G --prefix-cache-disk-limit 0 \
     --prefix-cache-pool unix:/tmp/selene-qual-tcp.sock

   # Host B (replace HOST_A with Host A's routable name or IP)
   flare run CORE --host 127.0.0.1 --port 8000 \
     --prefix-cache-memory 4G --prefix-cache-disk-limit 0 \
     --prefix-cache-drain-on-shutdown=on \
     --prefix-cache-pool HOST_A:9200
   ```

   Confirm `selene_pool_sessions 2` on Host A's `/metrics`.

4. **Cross-host peer relay**: send `P1` to Host A's `/v1/chat/completions` endpoint and confirm
   `selene_pool_index_entries` increases above `0`. Next send `P1` (or a continuation extending
   `P1`) to Host B's `/v1/chat/completions` endpoint while `P1` is absent from Host B's local
   DRAM. Compare Host A's `/metrics` before and after the request to confirm increments in
   `selene_pool_claims_total{state="Copied",reason="ReasonNone"}`,
   `selene_pool_channel_windows_total{carrier="stream"}`, and
   `selene_pool_channel_bytes_total{carrier="stream"}` (with
   `selene_pool_lookups_total{status="LookupOk"}` rising as supporting evidence), and that Host B
   returns `usage.prompt_tokens_details.cached_tokens > 0` with a coherent completion.

5. **Remote put and manager-store restore**: send `P2` to Host B so Host B publishes `P2` into
   local DRAM, then send `SIGTERM` to Host B so `--prefix-cache-drain-on-shutdown=on` drains DRAM
   checkpoints directly to the manager over `DATA_CHANNEL` (`PutBegin`). After Host B exits
   cleanly, poll Host A's `/metrics` until `selene_puts_total{outcome="ok"}` and
   `selene_pool_channel_bytes_total{carrier="stream"}` have increased and `selene_pool_puts_open`
   is `0`. Restart Host B with the same Phase 1 Host B command (empty DRAM,
   `--prefix-cache-disk-limit 0`) and send `P2` to Host B. Compare Host A's `/metrics` before and after the request to confirm
   `selene_pool_claims_total{state="Copied",reason="ReasonNone"}` and
   `selene_pool_channel_bytes_total{carrier="stream"}` increment again and Host B returns
   `usage.prompt_tokens_details.cached_tokens > 0`.

6. **Data-port unreachable negative control**: add a host firewall rule that silently drops all
   TCP packets (new and established) between Host B and Host A's data port (`9201`) while leaving
   the control port (`9200`) open. Send `P3` to Host A, then send `P3` to Host B. Under a silent
   drop, the instance's 3 s data-channel connect timeout (`CONNECT_TIMEOUT`) races the manager's
   3 s default claim progress timeout (`PROGRESS_TIMEOUT`). Confirm Host B still completes `P3`
   via local recomputation (`usage.prompt_tokens_details.cached_tokens == 0`, without hanging),
   `selene_pool_claims_total{state="Failed",...}` increases by at least `1` with
   `reason="NoProgress"` (typically), `reason="CopyError"`, or `reason="Cancelled"` and no new
   `state="Copied"` increment occurs for `P3`, and poll `/metrics` (up to 20 s for socket I/O drain) to confirm
   `selene_pool_claims_in_flight`, `selene_pool_puts_open`, and `selene_pool_quarantined_bytes`
   all return to `0`. Remove the
   firewall rule, record a fresh baseline of failure counters, send `P4` to Host A, and confirm
   `P4` restores cleanly on Host B (`selene_pool_claims_total{state="Copied",reason="ReasonNone"}`
   and `selene_pool_channel_bytes_total{carrier="stream"}` increment, and `cached_tokens > 0`).

7. **Abrupt peer death recovery**: seed `P5` on Host A. If the link is too fast to catch a
   transfer in flight, temporarily rate-limit Host A's data port `9201` with `tc` so the transfer
   spans at least a second while keeping each window well under the 3 s default progress timeout
   (if `NoProgress` or `Deadline` appears before `kill -9`, loosen the rate limit). Start
   requesting `P5` on Host B, observe `selene_pool_claims_in_flight >= 1` on Host A's `/metrics`,
   and immediately send `SIGKILL` (`kill -9`) to Host B's `flare` process while the claim is in
   flight. Confirm the kill interrupted the transfer
   (`selene_pool_claims_total{state="Failed",reason="RequesterLost"}` or `reason="CopyError"`
   increases by at least `1` with no new `state="Copied"` increment for `P5`; if `P5` completed
   as `Copied` before `kill -9` landed, repeat with a fresh prefix and adjusted rate limit).
   Confirm `selene_pool_sessions` drops by `1` and poll `/metrics` (up to 20 s for socket I/O
   drain) to confirm `selene_pool_claims_in_flight`, `selene_pool_puts_open`, and
   `selene_pool_quarantined_bytes` all return to `0`. Remove any temporary `tc` rule, record a
   fresh baseline of failure counters, restart Host B with the Phase 1 Host B command, confirm
   `selene_pool_sessions 2`, seed `P6` on Host A, and confirm `P6` restores cleanly on Host B.

8. Stop both instances and send `SIGTERM` to `selene` on Host A. Confirm `selene` exits `0`
   without logging `selene: shutdown left ... dirty records`.

### Phase 2: TLS (encrypted control and data connections)

1. Generate a CA (`ca.pem`) and a server certificate (`server.pem`, `server-key.pem`) whose
   Subject Alternative Name (`DNS:` or `IP:`) matches the exact host name or IP address Host B
   dials, following [Certificates](network-operations.md#certificates). Copy `ca.pem` to Host B.

2. Start the manager on Host A with TLS enabled (using a fresh `--name`, `--socket`, and `--root`):

   ```sh
   selene --name qual-tls --socket /tmp/selene-qual-tls.sock \
     --root /var/lib/selene-qual-tls --memory 4G --nvme 16G --staging 1G \
     --listen 0.0.0.0:9200 --listen-data 0.0.0.0:9201 \
     --tls-cert server.pem --tls-key server-key.pem \
     --metrics 127.0.0.1:9100
   ```

   Confirm stderr logs `selene: warning: network listening enabled on 0.0.0.0:9200 (TLS, data on 0.0.0.0:9201)`
   and `/metrics` reports `selene_pool_ready 1` and `selene_pool_state 3`.

3. **TLS negative controls**: run the two client checks below on Host B before starting the valid
   Host B instance (with Host B's GPU and HTTP port idle) and confirm each fails startup without
   opening a session (`selene_pool_sessions` unchanged), then run the manager-side `--rdma`
   check:

   - **Untrusted CA (client)**: start `flare run` on Host B with
     `--prefix-cache-pool tls:HOST_A:9200` using a CA that did not sign `server.pem` (either the
     host trust store without `ca.pem`, or `--prefix-cache-pool-ca wrong-ca.pem`). Startup must
     fail immediately with `cannot verify the pool manager over TLS` and `--prefix-cache-pool-ca`
     in the diagnostic.
   - **Plaintext client against TLS manager (client)**: start `flare run` on Host B with bare
     `--prefix-cache-pool HOST_A:9200`. Startup must fail when the 30 s `STARTUP_WAIT` retry
     deadline expires, logging `cannot attach the configured prefix cache pool:` with
     `remove --prefix-cache-pool` and opening no session.
   - **RDMA with TLS (separate manager invocation, `--features rdma` builds)**: run a separate
     `selene` command that includes `--listen` alongside `--tls-cert`, `--tls-key`, and `--rdma`:

     ```sh
     selene --name qual-rdma-tls --socket /tmp/selene-qual-rdma-tls.sock \
       --listen 0.0.0.0:9200 --tls-cert server.pem --tls-key server-key.pem --rdma
     ```

     Validation runs before binding any socket and exits non-zero; on an `--features rdma` build,
     stderr must report `RDMA transfers are not encrypted, so --rdma cannot be combined with TLS`
     (on a default build without `--features rdma`, `--rdma` is rejected earlier because the
     feature is absent).

4. **Encrypted transfers and fault recovery**: start Host A's local instance on
   `unix:/tmp/selene-qual-tls.sock` (`--prefix-cache-memory 4G --prefix-cache-disk-limit 0`) and
   Host B's remote instance with the Phase 2 Host B command:

   ```sh
   flare run CORE --host 127.0.0.1 --port 8000 \
     --prefix-cache-memory 4G --prefix-cache-disk-limit 0 \
     --prefix-cache-drain-on-shutdown=on \
     --prefix-cache-pool tls:HOST_A:9200 --prefix-cache-pool-ca ca.pem
   ```

   (Alternatively, install `ca.pem` in the host CA bundle and omit `--prefix-cache-pool-ca`.)
   Repeat Steps 4, 5, 6, 7, and 8 from Phase 1 using the Phase 2 Host B command on every Host B
   restart. Optionally capture packets on both `--listen` (`9200`) and `--listen-data` (`9201`)
   to verify TLS handshakes occur on both ports and no plaintext control frames or KV payload
   bytes cross the wire.

### Pass conditions

Every condition below must hold across Phase 1 (TCP) and Phase 2 (TLS) as applicable:

| Area | Pass condition |
|---|---|
| Manager readiness and mode | `selene_pool_ready` is `1` and `selene_pool_state` is `3` before instances attach; stderr warning reports `(plaintext, data on ...)` in Phase 1 and `(TLS, data on ...)` in Phase 2. |
| Session attachment and negative controls | Valid instances reach `selene_pool_sessions 2`; all four client negative controls (Phase 1 Step 2: TLS client vs plaintext manager and CA file without `tls:`; Phase 2 Step 3: untrusted CA and plaintext client vs TLS manager) fail instance startup with the expected pool/TLS diagnostic without incrementing `selene_pool_sessions`; on `--features rdma` builds, combining `--rdma` with `--listen`, `--tls-cert`, and `--tls-key` fails manager startup with the unencrypted-RDMA diagnostic. |
| Cross-host transfer completion | Both peer relay and manager-store put/restore succeed on fresh, non-overlapping prefixes in each phase: `selene_puts_total{outcome="ok"}` increments on remote shutdown drain; during each restore request, `selene_pool_claims_total{state="Copied",reason="ReasonNone"}`, `selene_pool_channel_windows_total{carrier="stream"}`, and `selene_pool_channel_bytes_total{carrier="stream"}` all increase (`carrier="rdma"` stays `0`) while Host B (with `--prefix-cache-disk-limit 0`) returns `usage.prompt_tokens_details.cached_tokens > 0` with coherent completions. `selene_pool_lookups_total{status="LookupOk"}` rises as supporting evidence. |
| Integrity and healthy-path errors | During healthy transfers (relative to the pre-phase or post-fault baseline), no `selene_pool_claims_total{state="Failed",...}` series of any reason (including `Checksum`, `CopyError`, `NoProgress`, `NoWindows`, `Deadline`, `SourceLost`, `RequesterLost`, `Cancelled`, `SourceTimeout`), no `selene_pool_claims_refused_total{reason="NoWindows"}`, and neither `selene_pool_codec_incompatible_total{action="lookup"}` nor `selene_pool_codec_incompatible_total{action="claim"}` increases. |
| Fault handling and window reclamation | Silently dropping `--listen-data` traffic fails the claim (`state="Failed"` with `NoProgress`, `CopyError`, or `Cancelled`, and no new `Copied`) while Host B still completes `P3` locally (`cached_tokens == 0`). An in-flight `SIGKILL` of Host B interrupts the claim (`state="Failed"` with `RequesterLost` or `CopyError`, and no new `Copied` for `P5`). After each fault, `selene_pool_claims_in_flight`, `selene_pool_puts_open`, and `selene_pool_quarantined_bytes` all return to `0`, and a follow-up restore of a fresh prefix succeeds with `state="Copied",reason="ReasonNone"`. |
| Clean shutdown | `SIGTERM` drains `selene` (`selene_pool_state` is `4` if scraped while a drain is in progress) and exits `0` with no `selene: shutdown left ... dirty records` warning on stderr. |

## Limitations

- The automated `cargo test` data-channel suites run over loopback (and Soft-RoCE for RDMA), so
  they exercise the framing, the fencing and the faults but not a real network's latency or loss;
  use [Two-host data-channel qualification (TCP and TLS)](#two-host-data-channel-qualification-tcp-and-tls)
  above to qualify real cross-host TCP and TLS links.
- A peer killed mid-transfer is a connection that drops (and a queue pair that is destroyed); a
  half-open connection is bounded by the 20 s write and read limits and the claim's progress timeout.
- The automated suites cover the CPU data path and shared-memory windows. They do not include GPU
  transfer, scheduling or model execution time.
