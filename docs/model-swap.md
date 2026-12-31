# Turn-Based Multi-Model Swapping (`flare swap`)

`flare swap <CATALOGUE.toml>` hosts a multi-model inference catalogue across one or more
single-core `flare run` workers (or attached Orbit rank-zero HTTP endpoints) when total model
footprints exceed physical GPU VRAM. Single-core execution in `flare-helios` and zero-argument
`flare run <CORE>` remain unchanged: `flare swap` supervises child workers with
`--no-wake-on-request --no-advertise` and transitions inactive workers through CUDA Virtual
Memory Management (VMM) sleep (`POST /v1/sleep?level=1|2`) and wake (`POST /v1/wake_up`),
falling back to process shutdown and cold respawn when VMM sleep is unsupported.

## Command-line interface

```sh
flare swap catalogue.toml [--host HOST] [--port PORT] [--api-key-file PATH] [--flare-bin PATH]
flare swap catalogue.toml --validate [--json]
flare swap --simulate-builtin <busy|alternate|mixed|flood|broken|all> [--json]
```

- `flare swap` reads its catalogue TOML file directly without requiring `HOME` or modifying
  `~/.config/flare/config.toml`; passing global `--config PATH` forwards `--config PATH` to
  spawned child `flare run` workers.
- `--validate` parses and validates pools, model entries, alias collisions, alias groups, keys,
  and scheduler parameters, exiting `0` without binding a socket or launching child processes.
- `--simulate-builtin` runs the deterministic virtual-clock discrete-event simulator
  (`flare::swap::sim`) comparing `fifo` against `turns` across reference single-GPU VMM-sleep
  traffic profiles.

## Catalogue TOML schema

All sections enforce `deny_unknown_fields`:

```toml
global_ttl = "0s" # "0s" or "off" disables idle auto-unloading

[listen]
host = "127.0.0.1"
port = 8080
# api_key = "..."          # mutually exclusive with api_key_file
# api_key_file = "/path"
max_body_bytes = "32M"
synthesize_missing_timings = false # inject approximate timings on engines omitting #1002 timings

[pools]
gpu0 = 32000               # positive integer units; omitted => exclusive pool `default = 1`
ram = 128000

[models.qwen-coder]
core = "Qwen/Qwen3-Coder-30B-FLARE" # mutually exclusive with `endpoint = "http://127.0.0.1:8001"`
aliases = ["coder"]
gpus = [0]
# tensor_parallel = 1
# deployment = "default"
# port = 18001             # optional fixed localhost port for spawned child worker
memory_limit = "30G"
# kv_cache_limit = "auto"
max_concurrency = 8
capacities = { gpu0 = 30000, ram = 16000 }
evict_cost = 10
sleep_level = "2"          # "1", "2", "auto", or "process"
sleep_timeout = "30s"      # 1s..=3600s drain timeout passed to POST /v1/sleep
# warm_index = true        # optional query flag passed to POST /v1/sleep
startup_timeout = "300s"
stop_timeout = "30s"
ttl = "0s"
preload = false
extra_args = []            # optional extra CLI args appended to child `flare run`

[models.glimmer-30b]
core = "/srv/cores/glimmer-30b.safetensors"
aliases = ["glimmer"]
gpus = [0]
memory_limit = "30G"
max_concurrency = 4
capacities = { gpu0 = 30000, ram = 24000 }
evict_cost = 10
sleep_level = "1"
sleep_backing = "host_ram" # "host_ram" or "host_vmm"
wake_mode = "blocking"     # "blocking" or "progressive"

[alias_groups."coder-ha"]
models = ["qwen-coder", "glimmer-30b"]
balance = "loaded"         # "ordered" (""), "loaded", "least-busy", or "overflow"
unlisted = false           # omit from GET /v1/models when true
# band = 0                 # optional priority band override for group traffic
# spill = 1                # overflow primary concurrency threshold before spilling
# full = 4                 # overflow primary hard limit
# limits = { "glimmer-30b" = { max_tokens = 32768, text_only = true } }
# needs = {}               # optional overflow member capability constraints

[keys.farm]
token = "sk-farm"          # mutually exclusive with token_file = "/path/to/token"
band = 0
wake_classes = ["interactive"]

[scheduler]
policy = "turns"           # "turns" or "fifo"
fifo_priority = false      # priority-order queued bands when policy = "fifo"
min_turn = "10s"
min_turn_by_band = ["6s", "0s", "0s"]
idle_release = "3s"
idle_release_by_band = ["1s", "3s", "10s"]
quick_release = "300ms"    # "off" disables single-caller quick release
quick_cooldown = "30s"
max_wait = "0s"
band_weights = [4.0, 2.0, 1.0]
queue_timeout = ["5m", "10m", "30m"]
turn_factor = 2.0
max_turn_swap = "15s"
default_swap_cost = "5s"
swap_cost = { "qwen-coder>glimmer-30b" = "2s", "glimmer-30b>qwen-coder" = "4.5s" }
fail_backoff = "60s"
max_fail_backoff = "15m"
restore_after_failed_start = false
max_queued = 256
max_queued_bytes = "256M"
disruption = {}            # model_id = "allowed" | "when_idle" | "never"
keep_one_copy = []         # [["rep-a", "rep-b"]]
band_header = "X-Flare-Request-Class"
caller_header = "X-Flare-Caller"
default_band = 1
classes = { interactive = 0, agent = 1, batch = 2 }
key_bands = {}             # optional key_name -> band override table
person_guard = { concurrency = 0, window = "5m" }
preempt = { after = "0s", max_replays = 2, max_body_bytes = "32M" }
```

## Alias groups and named routing

- Direct requests match canonical model IDs or declared `models.<id>.aliases`. Child `flare run`
  workers are launched with a single `--served-model-name <id>`, while the swap proxy rewrites
  outbound JSON `model` fields to `<id>` and echoes direct `models.<id>.aliases` back in
  buffered JSON and SSE `data:` responses without requiring multi-alias CLI flags on child
  workers. Unknown model names fail before scheduler enqueue without waking any sleeping worker,
  returning OpenAI `404` (`code: "model_not_found"`) or Anthropic `404`
  (`type: "not_found_error"` on `/v1/messages*`).
- On Unix, `flare swap` traps `SIGINT` and `SIGTERM` and sends `SIGTERM` before `SIGKILL` after
  `stop_timeout` when stopping child workers; on non-Unix platforms, child termination falls back
  to `Child::kill()`.
- `alias_groups` select among available member models (excluding models in active `fail_backoff`
  or within the `30 s` pre-first-byte failure window) and attach `X-Flare-Swap-Model` and
  `X-Flare-Swap-Alias-Group` response headers:
  - `ordered`: first listed available candidate.
  - `loaded`: first listed `Ready` candidate, warming `models[0]` in the background at most once
    per `60 s` when starting `models[0]` does not evict the answering stand-in.
  - `least-busy`: `Ready` candidate with minimum active + queued load (ties broken by list order).
  - `overflow`: keeps requests on `models[0]` while load is below `max(spill, 1)` and not `full`,
    spilling additional conversations onto `Ready` replicas that satisfy `limits` (`max_tokens`,
    `text_only`) and `needs`, while pinning multi-turn conversations for `30 min` via FNV-1a
    prefix hashing so conversation turns stay with their prefix cache.

## Turn-based scheduler invariants

- **Turn grouping and directional swap-cost learning:** A loaded model holds its capacity for at
  least `max(min_turn, turn_factor * swap_cost_from(leaving, arriving))` (or `min_turn_by_band`
  when nonzero for the highest-priority waiting band), ending early when idle for
  `idle_release_by_band[band]` (or `quick_release` once per `quick_cooldown` when the last caller
  to finish on the loaded model switches directly to another model). Completed swaps fold
  measured duration into per-model and directional (`from+...>to`) estimates via
  `(previous + measured) / 2`.
- **Door closing, slow-swap protection, and pre-first-token preemption:** When a turn expires and
  a waiting candidate's directional swap cost is at most `max_turn_swap` (or the oldest waiter has
  waited at least half its band's `queue_timeout`), the active model's admission door closes:
  in-flight requests finish draining, new arrivals queue, and the VMM sleep/wake transition runs
  once `in_flight == 0`. When `preempt.after > 0` and a band-0 request waits behind a closed
  door, uncommitted (`band > 0`) requests that have not yet delivered their first non-comment
  response byte are cancelled upstream and re-queued preserving their initial arrival position.
- **Availability guards (`disruption`, `keep_one_copy`, `wake_classes`, `fail_backoff`):**
  `keep_one_copy` treats the last serving member of a replica set as `disruption = "never"` and
  pins at least one surviving replica across multi-victim eviction plans. Keys listed in
  `wake_classes` serve immediately on open `Ready` models regardless of class, while unlisted
  classes targeting unloaded models return HTTP `409 Conflict` (`code: "model_not_loaded"`)
  without starting a swap or refreshing idle `ttl`. Failed starts enter exponential
  `fail_backoff` doubling up to `max_fail_backoff` (`HTTP 503`, `Retry-After`).

## HTTP discovery and observability endpoints

- `GET /health` (unauthenticated): `{"status": "ok", "models_ready", "models_sleeping", "models_total"}`.
- `GET /v1/models` and `GET /v1/models/{model}`: aggregated OpenAI model list across all
  catalogue models (caching live Helios cards once woken and attaching `flare_swap` lifecycle
  metadata) and listed `alias_groups`.
- `GET /v1/scheduler` (and `/api/scheduler`): live JSON `SchedulerReport` (`swaps`,
  `failed_starts`, `timeouts`, `refused`, `quick_releases`, `door_closed_seconds`, `preempted`,
  `preempted_seconds`, per-model `models[]`, and directional `pairs[]`).
- `POST /v1/models/unload` and `POST /v1/models/unload/{model}`: drains and sleeps/stops all or
  one catalogue model.
- `GET /metrics` (unauthenticated, Prometheus text 0.0.4 or `?format=json`): exports
  `flare_scheduler_*` (`swaps_total`, `failed_starts_total`, `timeouts_total`, `refused_total`,
  `quick_releases_total`, `door_closed_seconds_total`, `preempted_total`,
  `preempted_seconds_total`, `waiting{model,band}`, `running{model}`, `limit{model}`,
  `oldest_wait_seconds{model}`, `swapping{model}`, `swap_cost_seconds{model}`,
  `turn_seconds{model}`, `door_closed{model}`, `held{model}`, `backoff_seconds{model}`,
  `pair_swap_cost_seconds{from,to}`) and `flare_swap_*` (`model_sleeping{model}`,
  `model_sleep_level{model}`, `sleeps_total{model,level}`, `wakes_total{model}`,
  `cold_starts_total{model}`, `stops_total{model}`, `requests_total{model,status}`, plus
  per-request `timings`-derived `prompt_tokens_total`, `cached_tokens_total`,
  `generated_tokens_total`, `prompt_seconds_total`, `predicted_seconds_total`,
  `last_prompt_per_second`, and `last_predicted_per_second`).
