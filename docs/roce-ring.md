# RoCE ring transport

Flare's experimental `--roce-ring` option serves tensor-parallel ranks cabled in
rank order without a switch. By default (`Shape::HairpinRing`), ranks open
direct RoCEv2 queue pairs to every peer and rely on intermediate ConnectX-7 NIC
hardware hairpinning (`2..=4` ranks); adding `--roce-proxy` (`Shape::Ring`)
connects each rank to its neighbors only and forwards multi-hop transfers
through a native CPU proxy (`2..=16` ranks). Each model recipe determines which
tensor-parallel sizes it can prepare, and the multi-host preparation rendezvous
admits two, three, or four ranks.
GLM-5.3 Flash, MiMo V2.6, DeepSeek V4 Flash, and Qwen3.8 Flash prepare multi-host TP2 and TP4 cores;
Inkling 2 Small NVFP4 prepares multi-host TP4 cores.

Ring routing applies to RoCEnante's one-shot reductions, two-shot reductions,
and variable-length gathers. The collective algorithms and arithmetic belong
to the prepared GPU programs. Routing, registered relay buffers, and RDMA
progress belong to the native transport. Serving has no Python callback,
runtime compilation, or steady-state GPU allocation.

Checkpoint reads, prepared exports, and core distribution use multi-stream
TCP on the discovered CX7 interfaces independently of the RDMA proxy. Direct
mode connects to the peer rank; `--roce-ring` and `--roce-chain` select neighbor
relays. Preparation
owns one native transfer helper per rank and needs no Orbit agents. Serving
owns its core receiver and relay, whether ranks start manually, through
`flare run --hosts`, or through Orbit. Agent-based prestaging uses
authenticated agent sessions and signed grants. See
[checkpoint range reads](multi-host.md) and
[core transfers](orbit.md#core-transfers-through-fabric-interfaces).

The ring or chain can run over a switch or hosts cabled directly to their
neighbors. With `--roce-ring` or `--roce-chain` (default modes for native
serving), every rank opens direct RoCEv2 queue pairs to every peer without CPU
proxy relaying, relying on ConnectX-7 NIC-level hardware hairpin (`skip_sw`
`in_hw`) configured on intermediate hosts to forward non-neighbor RoCEv2 packets
between physical ports. Adding `--roce-proxy` (`--roce-ring --roce-proxy` or
`--roce-chain --roce-proxy`) runs forwarding on host CPUs through the native
proxy.

## Rank order and routes

Ranks form the cycle `0,1,...,N-1,0`. With exactly one candidate per rank,
the cluster's node list in the controller's orbit file gives the rank order.
Longer lists can skip unsuitable nodes during placement; use an exact list
and inspect the printed placement to preserve physical neighbor order.
During preparation, each peer's `ignition join --rank` assigns the
corresponding position.

For example, a cluster listing `maxwell, ampere, faraday, hertz`:

```mermaid
flowchart LR
    r0["0: maxwell"] <--> r1["1: ampere"]
    r1 <--> r2["2: faraday"]
    r2 <--> r3["3: hertz"]
    r3 <--> r0
```

With `--roce-proxy` (`Shape::Ring`), only neighboring queue pairs connect: a
transfer to a neighbor uses a direct RDMA write, and a transfer to another rank
follows the shorter direction around the cycle through host CPU relays
(equal-length paths follow increasing rank numbers, wrapping at N). Under
default hardware hairpin (`Shape::HairpinRing`), every rank opens direct queue
pairs to every peer and intermediate ConnectX-7 NICs forward non-neighbor
packets in hardware (see
[Hardware-hairpin ring and chain](#hardware-hairpin-ring-and-chain-default---roce-ring----roce-chain)).

| Transfer | Path (`--roce-proxy`) | Forwarding (`--roce-proxy`) |
| --- | --- | --- |
| Rank 0 to rank 1 | `0 → 1` | Direct |
| Rank 0 to rank 3 | `0 → 3` | Direct |
| Rank 0 to rank 2 | `0 → 1 → 2` | Rank 1 relays the transfer |
| Rank 1 to rank 3 | `1 → 2 → 3` | Rank 2 relays the transfer |

Two ranks have one distinct neighbor each; three or more have two. A switch
does not add direct connections between non-neighbors in `--roce-proxy` ring mode.

Each serving host discovers its active RoCEv2 devices. Ranks exchange device
endpoints and plan up to two rails per neighbor. On a switched fabric, matching
device indexes carry the rails when their addressing permits it. With direct
cables, the planner pairs local and remote devices on a common IPv4 subnet.
It discovers at most four devices per host, allowing the two PCIe functions of
each cabled Spark port to participate. Every neighbor must have enough reachable
links for the selected rail count.

Flare does not configure interfaces, addresses, cables, switch forwarding, or
firewall rules. A physical ring needs both neighbor links and suitable RoCEv2
addressing already configured.

## Chains

`--roce-chain` serves the same cores over ranks cabled directly as a chain in
rank order: rank 0 and the last rank have one neighbor each and share no link.
By default (`Shape::HairpinChain`, `2..=4` ranks), intermediate ConnectX-7 NICs
forward non-neighbor packets in hardware. With `--roce-proxy` (`Shape::Chain`,
`2..=16` ranks), routes connect neighbors only, and a transfer to a non-neighbor
always moves toward its target along the chain, so every rank between the two
relays it on the host CPU (the ends relay nothing). A four-rank chain on hosts
cabled `0-1`, `1-2`, `2-3`:

| Transfer | Path | Forwarding (`--roce-proxy`) |
| --- | --- | --- |
| Rank 0 to rank 1 | `0 → 1` | Direct |
| Rank 0 to rank 3 | `0 → 1 → 2 → 3` | Ranks 1 and 2 relay the transfer |
| Rank 3 to rank 1 | `3 → 2 → 1` | Rank 2 relays the transfer |

A chain is any contiguous stretch of a larger cabled ring, so a group that
leaves part of the ring to other work is a chain even when the whole ring is a
cycle. Under `--roce-proxy`, relay mailboxes, credits, acknowledgments and the
two-shot release wait are the ring's. Every rank must select the same shape: the
ranks exchange it
before planning routes and refuse a mismatch, since a chain rank plans no
route to the far end that a ring rank would wait for. `--roce-ring` and
`--roce-chain` exclude each other. Checkpoint reads, prepared exports and core
distribution follow the same chain routes.

## Transfer progress and buffer ownership

Captured GPU kernels exchange data through a registered host region whose
layout and address are recorded in the core. Kernels stage payloads and
publish readiness words; the proxy posts RDMA writes and publishes the flags
that receiving kernels wait for. The proxy performs transport work, not the
model's reductions.

CPU-proxy ring and chain modes (`--roce-proxy`) also allocate registered host
memory on each rank at startup, sized for the group: about 2.008 MiB per rank in
the group, so 8.03 MiB on each rank of a four-rank group and 32.13 MiB at
sixteen ranks. This region contains sixteen relay mailboxes, acknowledgment
words, and outgoing descriptors for every origin rank and each of two rails. It
is separate from captured graph storage and the core's collective region. Relay
payloads occupy at most 64 KiB per packet. Hardware-hairpin modes allocate no
CPU relay mailboxes.

A transfer from rank 0 to rank 2 through rank 1 proceeds as follows:

1. Rank 0's proxy splits each rail's payload into bounded packets. It writes a
   packet into rank 1's mailbox reserved for origin 0 and that rail, then
   publishes the packet's serial number after its payload and descriptor.
2. Rank 1's proxy observes the serial number and validates the destination,
   bounds, and progress toward the destination. For a longer path, it forwards
   the packet to the next relay's mailbox. In this example, rank 2 is already
   its neighbor, so it writes directly into rank 2's collective region.
3. The final payload write is ordered before the destination's readiness flag.
   The last relay waits for its send completion, then acknowledges the packet
   to the preceding hop. Longer paths pass acknowledgments back through each
   relay to the origin.
4. Rank 0 keeps at most sixteen packets in flight on a rail: it reuses a mailbox
   slot only after the acknowledgment of the packet that last used that slot
   returns. Relay buffers and outgoing descriptors remain live until
   downstream acknowledgment permits reuse.

The acknowledgment protects data still being read by a NIC. Receiving GPU
programs consume data through their collective readiness flags and sequence
protocol; a relay acknowledgment does not mean the destination GPU has finished
using the payload.

Every origin has separate mailbox credit on each rail. A stalled origin does
not hold another origin's mailbox. While waiting for credit or completions, the
proxy also progresses incoming relay work. Packets advance toward their
destination rather than circulating indefinitely.

Two-shot reductions need a further lifetime boundary. After posting its
all-gather writes, the proxy waits until its own sends have completed before
publishing `pipe_done`. The GPU kernel waits for that sequence before advancing
the epoch that permits the next operation to overwrite `pipe_send`. Receiving
every peer's output alone does not release a rank's own send buffer.

## Preparation and serving

Follow the [multi-host requirements](multi-host.md#requirements)
first. Use the same Flare revision and locked preparation dependencies on every
host. From each checkout root:

```sh
uv sync --locked --extra prepare --extra test
cargo build --release --manifest-path flare-cli/Cargo.toml
```

Preparation and serving use proxy ABI 14. Its proxy holds sixteen packets in flight per sender and
rail in ring mailboxes that the runtime allocates at startup (validated across ranks during
connect), serves the pipelined reduce-scatter, shard-gather, and closed-ring 1-hop bidirectional
reduce-scatter and shard-gather operations, connects four queue-pair lanes per rail, and exchanges
start-of-op credits between proxies. Cores recording proxy ABI 9, 10 or 11 have the same captured
region layout, so the runtime loads cores that record ABI 9, 10, 11 or 14. Serving does not enable
FlashInfer's all-gather relay. The chain topology is a mode of this layout, and startup rejects any
other proxy ABI before replay.

### Prepare across four hosts

On `maxwell`, choose an available rendezvous port. `--rendezvous` and
`ignition join` take an IPv4 address and port, not a host name; this example
uses `10.200.0.12` as `maxwell`'s preparation address. Export publishes to its
model cache; replace `CACHE_ENTRY` with the printed path to create a standalone core:

```sh
.venv/bin/ignition export glm-5.3-flash --gpus 0 --ranks 4 \
  --rendezvous 10.200.0.12:29630 --roce-ring --transfer-streams 8 \
  --max-concurrency 4 --verbose
.venv/bin/ignition convert CACHE_ENTRY --form packed --output /data/flare-runtime/glm53-ring-tp4.safetensors
```

Run the corresponding command on each peer from its checkout root:

```sh
# ampere: rank 1
.venv/bin/ignition join 10.200.0.12:29630 --rank 1 --ranks 4

# faraday: rank 2
.venv/bin/ignition join 10.200.0.12:29630 --rank 2 --ranks 4

# hertz: rank 3
.venv/bin/ignition join 10.200.0.12:29630 --rank 3 --ranks 4
```

Rank zero sends the `--roce-ring` setting to peers. The plan records `roce_ring`.
`ignition debug-serve` also accepts the option
with `--ranks` for development without core export.

Provision the shared preparation token described in the multi-host guide.
Peers fetch their requested checkpoint ranges through 1..64 streams (eight by
default), alternating the available rails. Rank 2 reads through rank 1 in the
four-host ring. Every rank owns one helper that remains available until all
transfers using that rank as a relay have completed. Frame authentication binds
checkpoint bytes to the source catalog; routes require no signatures or extra
credentials. Range bounds and completion counts are checked. Buffering is
bounded by stream count; one reusable 4 MiB memory-backed file feeds the native
weight loader without writing received weights to peer NVMe. Export payloads
return over the same channels; rank zero assembles and signs the core.
Metadata and coordination use the management rendezvous.

### Serve manually or with peer agents

On rank zero, start the complete core with `flare run CORE --rank 0
--rendezvous maxwell:29800 --roce-ring`. On each peer, start `flare run --rank R
--rendezvous maxwell:29800`. Peers receive missing shards through CX7; no agent
or route credentials are required. Core signatures and publisher acceptance
apply. The source and every relay stay available until all ranks have
verified their received data.

With paired peer agents, `flare run CORE --hosts ampere,faraday,hertz
--roce-ring` starts those peers in physical rank order while rank zero runs
locally. Both forms accept `--transfer-streams N` on rank zero (default 8).

### Serve through Orbit


From the controller, define the ring's exact node order in the orbit file:

```toml
[cluster.ring]
nodes = ["maxwell", "ampere", "faraday", "hertz"]
```

Then launch:

```sh
flare orbit run maxwell:/data/flare-runtime/glm53-ring-tp4.safetensors \
  --cluster ring --gpus 0 --roce-ring --host 127.0.0.1 --port 8001
```

The example binds HTTP to loopback on rank zero, so access it on Maxwell or
select a reachable bind with `--host`. It uses each node's installed agent
executable unless an explicit override is supplied. The grant carries
`--roce-ring` to every rank. When starting ranks manually, pass it on rank
zero; serving bootstrap sends the routing mode to the peers, and a peer that
selects a mode rank zero did not select fails.
Ranks that disagree about ring mode fail during transport record exchange.

Select ring mode explicitly during serving, including for a core prepared
with the option. The serving flag chooses routing independently of the
core's graph catalog. A core recording proxy ABI 9, 10, 11 or 14 whose captured
graphs use mesh-compatible collectives (`KIND_ONESHOT`, `KIND_PIPE_*`,
`KIND_VARLEN`) runs on either hardware hairpin or `--roce-proxy` without
re-export or changes to captured addresses. Cores prepared with
`ignition export --roce-ring` whose captured graphs emit closed-ring 1-hop
collectives (`KIND_RING2_STEP1`, `KIND_RING2_STEP2`, `KIND_RING_RS`,
`KIND_RING_AG`, `KIND_RING_RSAG`) require `--roce-proxy` (`Shape::Ring`): the
pinned FlashInfer proxy (`helios/native/roce_proxy.c`) gates those operations on
`c->ring != NULL && !c->ring_open`, which hardware hairpin leaves unset, so
Helios and `flare` reject launching such a core under any non-`Shape::Ring`
shape before replay and direct the operator to relaunch with
`--roce-ring --roce-proxy`. Preparation
on a physical ring also needs `--roce-ring`, because non-neighbor direct routes
are unavailable during warmup and capture. A chain (`--roce-chain`) uses the
neighbor transport for collectives, and its checkpoint loading and preparation
export follow the chain routes through the rank-owned helpers, as
[chains](#chains) describes.

## TCP data distribution

Bulk data uses the discovered fabric IPs while management connections carry
metadata and coordination. Direct topology connects to the peer; ring topology
forwards through neighbors. Every hop binds its local fabric address and checks
the expected peer interfaces. Failed fabric channels abort the operation without
falling back to management interfaces or changing host routes.

Orbit agent prestaging carries rank order, identities, and endpoints in its
signed grant and transfers through encrypted agent sessions. Serving ranks exchange
endpoints over rendezvous and transfer plain TCP bytes, with core signature
and stored-data verification. Manual preparation exchanges
endpoints through its rendezvous and authenticates checkpoint/export frames
with the shared preparation token, without encryption or signed routes. The
transport supports the dedicated fabric used to cluster Sparks in home and
small-office deployments.

| Workflow | Payload path |
| --- | --- |
| Checkpoint loading | Peers pull their tensor ranges from rank zero through authenticated channels, relayed by neighboring rank helpers where needed. |
| Preparation export | Peers return missing prepared files through the checkpoint transfer channels; rank zero assembles and signs the core. |
| Serving core distribution | Each destination pulls its rank's files directly or through the shortest ring path; intermediate ranks relay without storing the shard. |
| Agent prestaging | `orbit push` transfers rank files through authenticated agent sessions and neighbor relays. |

`--transfer-streams N` selects 1..64 concurrent TCP streams per destination
(default 8), split across the available rails. Checkpoint prefetch holds at
most one 4 MiB payload per stream, plus bounded transport buffers, and feeds
ordered native copies through a reusable memory-backed file descriptor. Export
receives one file per stream in bounded frames. Core distribution splits
each file's requested ranges among streams and preserves sparse holes.

Checkpoint reads validate immutable source snapshots and exact range bounds.
Export files are hashed before atomic publication; publication and temporary
hard-link removal share a lock so concurrent cache verification observes a
stable inode. Transfers and hashing run concurrently. On failure, sibling
connections are aborted and workers are joined; incomplete files are never
published. Cached payloads are verified and reused. Receivers verify the signed
core after transfer.

Stream counts increase CPU, memory, descriptor, and storage concurrency as well
as network concurrency. Orbit encryption, strided checkpoint reads, local hashing,
and shared PCIe bandwidth can limit throughput below the interface line rate.
See [Orbit transfers](orbit.md#core-transfers-through-fabric-interfaces) for
core caching and [multi-host preparation](multi-host.md#prepare-the-core)
for checkpoint admission and export details.

## Validation and limits

The preparation TCP validator exercises discovered CX7 endpoints, authenticated
checkpoint range reads, reverse payload transfers on retained channels, and
helper shutdown without Orbit. From matching Flare checkouts and preparation
environments, run one process per host:

```sh
.venv/bin/python -m tests.preparation.validate_checkpoint_fabric \
  --rank 0 --ranks 4 --ring --rendezvous maxwell:29631 \
  --streams 8 --mib 1024 --token-file ~/.config/flare/agent.token
```

Use ranks 1, 2, and 3 on peers with identical remaining options. Omit `--ring`
for a switched fabric, or use `--ranks 2` without `--ring` for two directly
connected hosts. Each peer verifies 1 GiB of checkpoint ranges and returns
256 MiB over eight authenticated streams. The validator reports transfer time
and interface byte counters. It does not prepare model graphs or assemble a
runtime core. Native socket tests also cover direct and ring paths, stream
failures, and worker cancellation.

FlashInfer provides a CPU-driven validator for the native RDMA proxy at
`tests/experimental/b12x/comm/validate_roce_ring_native.py` in the
[FlashInfer repository](https://github.com/local-inference-lab/flashinfer);
this repository holds no copy. It runs without a
CUDA context and checks mixed one-shot, two-shot, and variable-length transfers,
including empty contributions, unequal shards, delayed senders, and buffer
reuse. From a FlashInfer checkout at the revision pinned in `pyproject.toml`, run one
process per host with its rank, fabric devices, and GID index:

```sh
python3 tests/experimental/b12x/comm/validate_roce_ring_native.py \
  --rank 0 --world-size 4 --rendezvous maxwell:29783 \
  --iterations 120 --skew-rank 2
```

Use ranks 1, 2, and 3 on the other hosts. Set `--hca-names` and `--gid-index`
for the fabric; keep the other options identical. Add `--mesh` on every rank
to validate direct routing, or `--ring-open` to validate a chain. GPU graph
tests additionally exercise changing
message sizes, buffer ownership, and proxy failures during replay. Recovery
from a failed ring neighbor is unsupported; stop and restart all ranks together.

Ring transport is experimental. Qualified on four DGX Sparks cabled as a
physical ring: GLM-5.3 Flash TP4 (host CPU proxy, `--roce-ring --roce-proxy`,
covering preparation, export, native serving, fabric TCP checkpoint and export
transfer, signed-core verification, and coordinated shutdown) and
Qwen3.8-27B-NVFP4 / DeepSeek-V4.1-Flash TP4 (ConnectX-7 hardware hairpin with
128 KiB multi-hop pacing, default `--roce-ring`, requiring `mode legacy` with
an out-of-band sending-host TX Ethertype tagger scoped to multi-hop transit
destinations only; see [hardware validation](#hardware-validation)). Not
qualified: other recipes, other rank counts, `--roce-chain`, and x86_64 hosts.

## Protocol model and runtime checks

The [RoCEnante protocol models in FlashInfer](https://github.com/local-inference-lab/flashinfer/tree/f4ca6f08b7f697da521c212b5b02187a4d82e352/tests/experimental/b12x/comm/formal)
cover GPU staging, proxy posting, NIC payload reads, completion observation,
and relay acknowledgments as separate transitions. FlashInfer owns these models
because its GPU kernels and C proxy define the protocol. Flare vendors the
serving proxy in `helios/native/roce_proxy.c`; preparation uses the pinned
FlashInfer dependency. When changing the protocol, keep the vendored source
identical to the dependency after its provenance header and verify their ABI
and collective-region layouts together.

Flare enforces three boundaries around the protocol:

- Before replay, the native transport checks the core's proxy ABI, collective
  region layout, and routing table. Rank zero waits for every rank to connect.
- After CUDA reports a frame complete, the executor checks transport health
  before publishing its completion records. A proxy failure or GPU control
  error poisons the executor; a kernel timeout is a failed operation.
- At shutdown, the runtime drains replay streams while retaining the transport
  and core. The proxy stops and destroys queue pairs before memory
  registrations and core storage are released. An unconfirmed replay drain
  retains those resource owners until process exit.

The native conformance tests exercise the ABI, preflight rejection, and GPU
control-error interpretation without opening an RDMA device or CUDA context:

```sh
cargo test --manifest-path helios/Cargo.toml --features roce \
  --lib execution::roce::tests
```

This command requires a C compiler and libibverbs development files. Formal
checks use finite configurations and explicit progress assumptions described
with each model. They do not establish CPU/GPU/NIC cache coherence, unbounded
sequence-number behavior, fault recovery, or full-model serving correctness.
The RDMA validator and GPU replay tests exercise the implementation on hardware.

The serving proxy accepts collective generations 1 through 2,147,483,647.
An exhausted sequence fails before another transfer is posted and reports
`RoCE sequence space exhausted`; restart every rank to create fresh transports.
The limit keeps zero-initialized chunk-ready words distinct from staged data
and reserves zero as the healthy error sentinel. It applies to mesh and ring
routing, independently of the number of model steps or requests. Sequence wrap
is unsupported; restarting the proxy thread alone does not reset the runtime.

## Hardware-hairpin ring and chain (default `--roce-ring` / `--roce-chain`)

Both `--roce-ring` and `--roce-chain` (mutually exclusive) default to
hardware-hairpin routing (`Shape::HairpinRing` and `Shape::HairpinChain`) for
switchless physical topologies whose intermediate ConnectX-7 NICs forward
non-neighbor RoCEv2 UDP/4791 packets directly in hardware (`tc flower skip_sw`
`in_hw`), bypassing host CPU and PCIe relay hops. Add `--roce-proxy` to select
host CPU proxy relaying (`Shape::Ring` / `Shape::Chain`) on rings or chains
without NIC hardware hairpin configured.

### Route planning and proxy behavior

- Every rank opens direct RC queue pairs to every peer (`Shape::HairpinRing`
  and `Shape::HairpinChain` both have `relays() == false`), keeping proxy ABI
  14 and existing ABI 9, 10, 11, and 14 cores that use mesh-compatible
  collectives (`KIND_ONESHOT`, `KIND_PIPE_*`, `KIND_VARLEN`) working without
  re-export. Cores whose captured graphs emit closed-ring 1-hop ops
  (`KIND_RING2_STEP1/2`, `KIND_RING_RS/AG/RSAG`) require `--roce-proxy`
  (`Shape::Ring`) because `helios/native/roce_proxy.c` requires `c->ring != NULL`
  for those operations.
- Hardware hairpin currently admits `2..=4` ranks (`plan_shape_routes` rejects
  `5..=16` ranks for `Shape::HairpinRing` and `Shape::HairpinChain` so operators
  use `--roce-proxy`). Current pacing in `helios/native/roce_proxy.c` caps
  `128 KiB` in flight per `(HCA, peer)` rather than per egress HCA across all
  multi-hop peers; at `world <= 4`, intermediate ConnectX-7 hairpin RQ occupancy
  stays within `128 KiB` on a ring and `256 KiB` on a chain, below the `512 KiB`
  hairpin RQ SRAM budget.
- Direct physical neighbors use their point-to-point cable links, matching
  `--roce-proxy`.
- Peers whose planned route crosses intermediate NIC hardware hairpinning
  (`topology.hairpin_transit[peer] == true`, i.e., non-neighbor peers that lack
  verified direct or switched end-to-end rails) are marked at startup via
  `roce_set_hairpin_peers`; non-neighbor peers with verified switched end-to-end
  rails have `hairpin_transit[peer] == false` and run unpaced. `KIND_ONESHOT`
  collectives (`post_op`, up to the core's `slot_bytes`, at least `2 MiB` from
  Ignition) and 4-byte credits currently run unpaced at wire speed; multi-hop
  one-shot payloads larger than ConnectX-7's `512 KiB` per-rail hairpin RQ SRAM
  (`> 512 KiB` on 1 rail or `> 1 MiB` on 2 rails) require `--roce-proxy` until
  large one-shot pacing lands in FlashInfer. Multi-MB pipelined (`run_pipe_op`)
  and variable-length (`run_varlen_op`) collectives post unpaced peers first,
  then interleave hairpin-transit writes across rails in `<= 64 KiB` signaled
  segments capped at `128 KiB` in flight per `(HCA, peer)` across all lanes
  (with the 4-byte readiness `seq` flag chained inline onto each rail's final
  segment). Keeping per-`(HCA, peer)` transit occupancy strictly below
  ConnectX-7's `512 KiB` internal hairpin RQ SRAM at `world <= 4` eliminates
  `rx_out_of_buffer` drops during multi-MB 2:1 incast on stock `mode legacy`
  with factory Global Pause—requiring no PFC, DSCP, `switchdev`, or host CPU
  relay buffers.
- In a ring (`Shape::HairpinRing`), non-neighbor peers pair each rank's
  arc-entry device with the peer's arc-exit device along the shorter arc around
  the cycle. On equal-length arcs (diagonals `0 <-> 2` and `1 <-> 3` in a
  4-Spark ring), a two-rail topology splits traffic across both arcs: Rail 0
  crosses the clockwise arc and Rail 1 crosses the counter-clockwise arc,
  searching all clockwise/counter-clockwise rail slots to keep HCAs, PCIe
  links, and physical ports disjoint at both ends.
- In an open chain (`Shape::HairpinChain`, no closing link between rank `0` and
  rank `N-1`), every non-neighbor pair routes along the single chain path
  (`right_out[rank][h] -> left_out[peer - 1][h]` for `peer > rank`, mirrored
  for `peer < rank`), using distinct HCAs, PCIe links, and physical ports across
  all rails.
- Bulk TCP core distribution (`flare-cli/src/fabric.rs`) retains neighbor-relayed
  ring and chain paths so NIC hairpin rules need only offload RoCEv2 traffic.

### Host setup and verification

Flare does not modify host NIC eswitch mode, `tc` offload filters, static
routes, or ARP tables. Configure and verify hardware hairpin on each node
before launching `flare run --roce-ring`, `flare run --roce-chain`, or the
corresponding `flare orbit run` command (or add `--roce-proxy` to use the host
CPU proxy relay without NIC hairpin rules).

[scripts/setup_cx7_hairpin_ring.sh](../scripts/setup_cx7_hairpin_ring.sh)
generates (dry-run by default), applies (`--apply`), verifies (`--verify`), or
removes (`--teardown`) the per-node ConnectX-7 `tc flower skip_sw` L3 hairpin
rules (`pedit` MAC rewrite plus `mirred egress redirect`) and static `/32`
routes and permanent neighbor entries for a 4-node ring. On `--apply`, it
deletes existing hairpin priorities down to `refcnt = 0` before re-adding them
so a link or port bounce cannot leave `mlx5e_hairpin_entry` pinned to a stale
SQ.

Before running model traffic, confirm:

1. **Dual-PF ConnectX-7 `mode legacy` and Ethertype tagging:** Keep dual-PF
   ConnectX-7 ports in `devlink dev eswitch mode legacy` with factory IEEE
   802.3x Global Pause (do not switch dual-PF ports to `mode switchdev`, where
   cross-PF `mirred` offload fails and RDMA shifts off port 1). In `mode
   legacy`, ConnectX-7 RDMA RX steering intercepts standard IPv4 (`0x0800`)
   UDP/4791 transit frames into `rx_icrc_encapsulated` before `tc` ingress sees
   them even when `tc` reports `in_hw`. Bypassing RDMA RX steering in `mode
   legacy` requires two halves: an out-of-band TX Ethertype tagger on the
   sending host (for example, `mlx5dv_dr` RDMA TX steering rewriting only
   multi-hop transit destination frames to a non-`0x0800` Ethertype such as
   `0x88b5`/`0x88b8` — direct 1-hop peers share the same QPs and have no
   destination untag rule, so 1-hop frames must remain `0x0800`) paired with
   `scripts/setup_cx7_hairpin_ring.sh --transit-ethertype 0x88b5` on the
   intermediate host to match that Ethertype and restore `0x0800` before
   `mirred egress redirect`. Running the script without `--transit-ethertype`
   configures plain `0x0800` `tc` rules only and does not install TX Ethertype
   tagging.
2. Every intermediate node's transit filter reports `in_hw` (and not
   `not_in_hw`) in `tc -s filter show dev <if> ingress pref 100`.
3. Direct 2-hop RDMA latency (`ib_write_lat -d <local_hca> -x 3 -F --report_gbits <remote_mgmt_ip>`)
   succeeds across both diagonal pairs (`0 <-> 2` and `1 <-> 3`) on both arcs
   with zero dropped or retransmitted packets. Pass the remote host's management
   IP for the TCP handshake because hairpin filters forward RoCEv2 UDP/4791
   only, not TCP.
4. Monitor `rx_discards_phy`, `rx_out_of_buffer`, `packet_seq_err`, and
   `roce_adp_retrans` on intermediate ports to confirm zero drops under load.

### Hardware validation

- **Conditions:** Physical 4-node switchless dual-rail ConnectX-7 (`200 GbE`, FW
  `28.45.4028`, `MTU 9000`, `GID 3`, NVIDIA GB10) ring in `devlink eswitch mode
  legacy` using Ethertype-tagged transit frames and factory IEEE 802.3x Global
  Pause (no PFC, DSCP, or `switchdev`), single boot per arm comparing CPU proxy
  relay (`Shape::Ring`, `--roce-ring --roce-proxy`) against hardware hairpin
  (`Shape::HairpinRing`, default `--roce-ring`).
- **Dense `Qwen3.8-27B-NVFP4` TP4 core** (`530` speculative rounds, `2,601`
  tokens, `acc+1 = 4.908`, `6` prompts):
  - Pure-GPU step: `41.234 ms/round` (CPU proxy) vs. `39.321 ms/round`
    (hardware hairpin, `-1.913 ms` / `-4.64%`).
  - Aggregate E2E throughput: `114.39 tok/s` vs. `119.90 tok/s` (`+5.51 tok/s`
    / `+4.82%`).
  - Mean TTFT: `148.78 ms` vs. `143.90 ms` (`-4.88 ms` / `-3.28%`).
  - 2-hop `ib_write_lat` / `ib_write_bw`: `2.26–2.54 µs` / `202–214 Gb/s`
    (vs. `1.46 µs` 1-hop, `0` software packets).
  - ASIC transit across all 8 ring ports: `54.44 GB` (`16.74M` packets), `0`
    drops, `0` pauses, `0` errors.
- **MoE `DeepSeek-V4.1-Flash` TP4 core with `128 KiB` 2-hop diagonal pacing**
  (`C=1`/`C=4`/`C=8` streaming suite plus `temp=0.0` 4-stage phase probe,
  unmodified ABI 14 core, `62.83 GB` `100%` ASIC-forwarded with `SW = 0`):
  - Intermediate drops & RDMA errors: `0` `rx_out_of_buffer`, `0`
    `out_of_sequence`, `0` `packet_seq_err`, `0` `roce_adp_retrans` (down from
    `467,077` `rx_out_of_buffer` and `2,706` retransmissions when unpaced).
  - `C=1` mean TTFT (`6` prompts): `211.79 ms` (CPU proxy) vs. `207.59 ms`
    (paced hairpin, `-4.20 ms`); total non-spec prefill GPU time `4,162.00 ms`
    vs. `4,107.44 ms` (`-54.56 ms`).
  - Isolated cached decode (`128` tokens, `temp=0.0`): `1,388.92 ms` vs.
    `1,277.91 ms` (`-7.99%`).
  - `C=4` burst `batch=4` GPU step: `67.692 ms/rd` vs. `57.870 ms/rd`
    (`-14.51%`).
  - `C=1` / `C=4` / `C=8` E2E throughput: `85.65 / 125.90 / 167.61 tok/s`
    (CPU proxy) vs. `86.82 / 130.66 / 168.21 tok/s` (paced hairpin).
- **Limitations:** `Shape::HairpinChain` uses the same direct-QP hardware-hairpin
  and multi-hop pacing mechanism and is covered by route-planning unit tests,
  with live physical chain validation pending. Vendored `helios/native/roce_proxy.c`
  matches the pinned FlashInfer dependency byte-for-byte after its provenance
  header (`tests/preparation/test_roce_proxy_parity.py`).

## Failures

| Symptom | Check |
| --- | --- |
| `--roce-ring and --roce-chain require a multi-host core with 2..16 ranks` (Orbit) or `experimental RoCE ring requires 2..16 ranks` (serving rank) | Use a multi-host core with a supported rank count. The flag does not add model sharding geometries. |
| `core RoCE kernels use proxy ABI ...` | Align the preparation dependency and native executable; this runtime loads cores recording proxy ABI 9, 10, 11 or 14. |
| `RoCE rails have a link to rank ...` | Verify rank order, active ports, GIDs, and the IPv4 subnet shared by each neighbor pair. |
| `rank R selected RoCE transport shape ... where this rank selected ...`, or `rank zero did not select --roce-ring` | Select `--roce-ring` on rank zero and use matching binaries; serving bootstrap passes its routing mode to peers. |
| Proxy error or collective timeout | Stop the ranks together and inspect the originating rank's error. There is no automatic rerouting around a failed neighbor. |

The transport reports failed waits and RDMA errors through Helios's shared
failure handling. It does not switch to a different topology or publish a
failed collective as a completed model step.

## Implementation

| Component | Responsibility |
| --- | --- |
| [Fabric discovery and route planning](../helios/src/execution/roce_fabric.rs) | Finds host devices with per-HCA GIDs and builds symmetric neighbor routes. |
| [Native transport owner](../helios/src/execution/roce.rs) | Validates the core ABI and layout, registers its region, enables the ring, and retains transport resources. |
| [RDMA proxy](../helios/native/roce_proxy.c) | Posts direct, 1-hop closed-ring, and relayed writes, progresses mailboxes and acknowledgments, and releases two-shot send buffers. |
| [Serving distribution](../flare-cli/src/distribution.rs) | Receives and verifies rank cores before handing rendezvous sockets to serving. |
| [Cluster startup](../flare-cli/src/cluster.rs) | Exchanges endpoints and connection records before native replay. |
| [Collective preparation](../ignition/preparation/collectives.py) | Passes the routing choice to b12x and retains the transport through export. |
| [Agent fabric transfers](../flare-cli/src/orbit/agent.rs) | Streams core ranges through authenticated direct or relayed fabric connections. |
| [Fabric TCP planning](../flare-cli/src/fabric.rs) | Selects direct peer links and ring paths for ranks and agents. |
| [Rank channels](../flare-cli/src/fabric_transport.rs) | Owns native preparation and serving listeners and relays. |
| [Preparation transfer coordination](../ignition/preparation/host_ranks.py) | Distributes checkpoint ranges and receives, verifies, and publishes peer exports. |
| [CLI reference](cli-design.md#experimental-roce-ring-configuration) | Defines how preparation and native serving expose the option. |
