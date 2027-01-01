# Packaging and releases

Flare distributes native serving binaries as GitHub Release archives, an Ubuntu
24.04 Debian package, and a driver-only Linux serving container. None bundle
the CUDA toolkit, Python, Ignition, Heliopause, or model cores.

## Binary releases

On a version tag push, `.github/workflows/release.yml` publishes one archive
per platform and one Debian package per Linux architecture:

| Asset | Runner | Executables |
| --- | --- | --- |
| `flare-linux-amd64.tgz` | `linux-amd64-cpu32` | `flare/flare` (CLI) |
| `flare-linux-arm64.tgz` | `linux-arm64-cpu32` | `flare/flare` (CLI with RoCE transport) |
| `flare-windows-amd64.zip` | `windows-amd64-cpu16` (desktop launch verified on `windows-2025`) | `flare/flare.exe` (CLI), `flare/flare-app.exe` ([desktop client](../flare-winui/README.md)) |
| `flare-windows-arm64.zip` | `windows-11-arm` | `flare/flare.exe` (CLI), `flare/flare-app.exe` (desktop client) |
| `flare-linux-amd64.deb` | `linux-amd64-cpu32` | `/usr/bin/flare` (Debian package) |
| `flare-linux-arm64.deb` | `linux-arm64-cpu32` | `/usr/bin/flare` (Debian package with RoCE transport) |

Unversioned archive and Debian package names keep
`releases/latest/download/<asset>` stable across releases (the Debian control
package name remains `flare-inference`). Each release
also attaches `SHA256SUMS` covering the four archives, `install.sh` (Linux
standalone installer), and `install.ps1` (Windows 11 standalone installer).
Each archive and Debian package ships `LICENSE`, `NOTICE`,
`THIRD_PARTY_NOTICES.md`, `licenses/`, and `third_party/`
([third-party notices](../THIRD_PARTY_NOTICES.md)).
GitHub Releases exclude the serving container (`#serving-container`), Ignition,
Python, and model cores. Linux archives, Debian packages, and the serving
container include `flare selene` (alias `flare cache-server`; see
[Selene manager](../selene-manager/README.md)).

## Standalone installers and automatic updates

`packaging/install.sh` (Linux `amd64`/`arm64`) and `packaging/install.ps1`
(Windows 11 `amd64`/`arm64`) install from official GitHub Releases without
elevated privileges:

```sh
curl -fsSL https://github.com/NVIDIA/hyperflare-inference/releases/latest/download/install.sh | sh
```

```powershell
irm https://github.com/NVIDIA/hyperflare-inference/releases/latest/download/install.ps1 | iex
```

The `releases/latest/download/install.{sh,ps1}` URLs become available with the
first tagged release published after these scripts are merged.

Both scripts resolve the release tag via the `/releases/latest` HTTP redirect
(avoiding unauthenticated GitHub REST API rate limits), verify the platform
archive against `SHA256SUMS` (failing closed on mismatch), probe
`flare --version` against the resolved release version, and keep all bundled
license notices intact:

- **Linux (`install.sh`):** Extracts the archive into
  `${XDG_DATA_HOME:-$HOME/.local/share}/flare/versions/<version>/`, swaps
  `current` atomically, links `$HOME/.local/bin/flare -> current/flare`, retains
  the immediately previous version on disk, and writes `install.json`. Supports
  `--version`, `--install-dir`, `--bin-dir`, `--no-auto-update`, and
  `--uninstall`.
- **Windows (`install.ps1`):** Extracts `flare.exe`, `flare-app.exe`, and
  notices into `%LOCALAPPDATA%\Programs\Flare\`, adds the directory to User
  `PATH`, creates a Start Menu shortcut for `flare-app.exe`, and writes
  `install.json`. Supports `-Version`, `-InstallDir`, `-NoAutoUpdate`,
  `-NoShortcut`, `-NoPath`, and `-Uninstall`.

Only installations carrying `install.json` (`"schema_version": 1`, `"method": "installer"`) participate
in standalone self-updates (`flare update`) and opportunistic background
auto-updates; `.deb` packages (`/usr/bin/flare`), Orbit-managed agents
(`~/.local/lib/flare-agent/flare`), Docker images, manual archive extracts, and
`0.0.0` development builds never auto-update. Both installers refuse populated
non-installer-owned destinations, and `install.sh` requires `flock` and refuses
to overwrite an existing `bin/flare` entry that is not a symlink resolving
inside the install directory.

On installer-managed hosts, normal CLI invocations (and `flare-app.exe`
launches on Windows, excluding `flare agent`, `flare selene`, `flare update`,
and `--offline`)
opportunistically spawn a detached background check at most once every 6 hours
(with a 1-hour error backoff), strictly moving forward across stable
`vMAJOR.MINOR.PATCH` releases verified against `SHA256SUMS`, ELF/PE headers,
and `--version`. Active `flare run` processes are never interrupted; the next
invocation uses the updated binary and prints a one-shot
`[    OK    ] Updated Flare.  <from> -> <to>` row in startup logs. Disable
background auto-updates with `--no-auto-update` / `-NoAutoUpdate` at install
time or `[updates] auto = false` in `~/.config/flare/config.toml`.

Every executable loads the host NVIDIA driver at run time without bundling or
linking CUDA libraries, and embeds no publisher verification profiles
([production signing](signing.md)):

- **Linux (`amd64`, `arm64`).** Built inside `ubuntu:22.04` with Rust 1.94.1 so
  symbol versions stay at `GLIBC <= 2.35` (Ubuntu 22.04+, JetPack 6, Ubuntu
  24.04+). The `arm64` binary loads `libibverbs.so.1` lazily only for
  multi-host RoCE cores (`libibverbs.so` is absent from `DT_NEEDED`);
  single-host needs no RDMA packages, while RoCE needs `libibverbs1` and
  `ibverbs-providers`.
- **Windows (`amd64`, `arm64`).** Unsigned executables linked with
  `+crt-static`. `flare.exe` needs no Visual C++ Redistributable; `flare-app.exe`
  requires Windows 11 and bundles its Windows App SDK and Visual C++ runtime.

Committed checkouts keep version `0.0.0` in `flare-cli/Cargo.toml`,
`flare-winui/bridge/Cargo.toml`, `flare-winui/launcher/Cargo.toml`, and their
lockfiles; never commit version bumps. Push a `vMAJOR.MINOR.PATCH` tag on an
ancestor of the default branch: each job verifies the `0.0.0` baseline, applies
the tag version via `scripts/set_release_version.py`, compiles with Rust 1.94.1,
`--locked`, and `--profile dist` (ThinLTO, `codegen-units = 1`), and fails publication if any target fails. `workflow_dispatch`
runs the builds and checks at the supplied version (default `0.0.0`) and uploads
four archives and both Debian packages without creating a release. On tag
pushes, publication attaches all six artifacts, `SHA256SUMS`, `install.sh`, and
`install.ps1` to a draft release before publishing (`gh release create --draft`
then `gh release edit --draft=false`) to support GitHub immutable releases and
`gh release verify-asset`; delete a failed draft before rerunning.

See `.github/workflows/release.yml` and `packaging/archive.py` for build and
verification steps: Linux jobs check `GLIBC <= 2.35`, absent `libibverbs.so`
and `libstdc++.so` `DT_NEEDED`, notices, CLI help in clean
`ubuntu:22.04`/`24.04` containers without RDMA packages, and end-to-end
`packaging/install.sh` install/uninstall against a local HTTP release server;
Windows jobs verify isolated `flare.exe` (`dumpbin /dependents` without dynamic
VC++ CRT, CLI help, non-zero `agent` exit), end-to-end `packaging/install.ps1`
install/uninstall against a local HTTP release server, and isolated
`flare-app.exe` launch staying alive for 15 seconds (x86_64 desktop launch runs
in a separate `windows-2025` job because NVIDIA self-hosted Windows runners lack
an interactive desktop session).

Each Linux job packages the verified archive binary with
`packaging/debian/package.sh` and checks a local
install on its native architecture in Ubuntu 24.04. Tag builds require
`vars.FLARE_DEB_MAINTAINER`; unpublished `workflow_dispatch` builds use an
`example.invalid` address if the variable is unset.

Before release, the `apt-repo` job indexes both architectures, signs with an
ephemeral key, verifies the index with `packaging/apt_repo.py verify`, and
tests installation from the signed index on Ubuntu 24.04 `amd64`. It does not
use release signing credentials.

On tag pushes, only the serialized `publish-apt` job receives the production
signing key. It skips publication unless both `secrets.FLARE_APT_GPG_PRIVATE_KEY`
and `vars.FLARE_APT_BRANCH` are set. It authenticates any existing APT index
against the active key, merges its authenticated packages with the release
packages, and verifies the signed result. Before pushing `apt/` to the configured
branch, it checks that Ubuntu 24.04 accepts the index and lists the tag's package
version. `secrets.APT_GPG_PASSPHRASE` and `vars.FLARE_APT_GPG_KEY_ID` are
optional. Setting `vars.FLARE_APT_VALID_DAYS` requires re-signing before expiry;
the workflow does not renew signatures on a schedule. A `GITHUB_TOKEN` push
does not trigger a legacy branch-based Pages build. Serve `apt/` via a Pages
deployment workflow or an external static host.

Release runners have no NVIDIA GPU and run no crate test suites (`Rust CPU
tests` in `.github/workflows/rust-cpu.yml` runs crate tests on Linux x86_64,
Linux ARM64, and Windows x86_64, plus Linux RDMA feature compilation checks and
Helios RoCE unit tests; GPU tests run in `.github/workflows/gpu-tests.yml` on
SM120 Linux runners). All four binary release targets and desktop-launch
verification steps pass in `.github/workflows/release.yml`; GPU serving
qualification lives in [Windows serving](windows.md),
[the desktop client](../flare-winui/README.md), and
[model preparation and serving](model-preparation.md).

CPU tests in `tests/packaging/test_deb_and_apt_release.py` verify multi-arch
APT index generation and GPG signing with ephemeral keys. They do not qualify
native `.deb` installation on the `amd64` and `arm64` release runners, the
`apt-repo` container install, or tag publication through `publish-apt`.

## Serving container

The root `Dockerfile` compiles `flare` with Helios (`--profile dist`) into a Debian slim image
with no CUDA toolkit, Python, Ignition, Heliopause, weights, or compiler.
Helios loads host `libcuda.so.1` to replay a core prepared outside the
container ([runtime cores](model-preparation.md#runtime-cores)). The host needs
a compatible NVIDIA driver, Docker, and NVIDIA Container Toolkit.

```sh
docker build -t flare:local . && docker run --rm flare:local --version
```
One `Dockerfile` builds Linux `amd64` and `arm64` (natively or via Buildx);
ARM64 adds `libibverbs` and providers for RoCE (multi-host RoCE also requires
host RDMA passthrough and fabric networking).

```sh
docker run --rm --name flare \
  --gpus 'device=0,capabilities=compute' \
  --ulimit memlock=-1:-1 --stop-timeout 60 \
  -p 127.0.0.1:8000:8000 \
  --mount type=bind,src=/absolute/path/to/cores,dst=/models,readonly \
  flare:local run /models/model.safetensors \
  --publisher-keys /models/publisher.json --trust-store /models/trust.toml \
  --gpus 0 --host 0.0.0.0 --port 8000
```

- **User and mounts.** Runs as `10001:10001`; mounted files and parent
  directories must be readable by that UID/GID. Flare resolves its home
  directory from the system user database first and falls back to `HOME` only
  when the running UID has no user-database entry and `HOME` is an absolute path
  without `..` components. When `--user` picks an undefined UID, pass
  `-e HOME=/path` pointing to an absolute, user-controlled directory (default
  config, caches, and `~/.config/flare/trust.toml` resolve under `HOME`; pass
  `--trust-store` and `--core-cache` when mounting those paths separately), or
  Flare exits with `cannot resolve home directory`. Mount runtime files and
  public keys only
  (never private signing keys). Use `-it` with a writable trust mount for
  first-use approval, or unattended flags
  ([signing and local development](cli-design.md#signing-and-local-development)).
- **GPU mapping.** Docker `--gpus` selects host devices with
  `capabilities=compute` (no CUDA runtime, cuBLAS, or NCCL required in the
  image); video-generation cores require `capabilities=compute,video` so the
  NVIDIA container runtime exposes the host NVENC library
  (`libnvidia-encode.so.1`). Flare `--gpus` indexes container-visible devices
  (host `device=4,5` maps to Flare `--gpus 0,1`).
- **Signals, auth, and mDNS.** `flare` runs as PID 1 and drains replay on
  `SIGTERM` within `--stop-timeout` (pass `--api-key-file` for auth). A
  `0.0.0.0` listener triggers [mDNS advertisement](api.md#mdns-advertisement),
  which cannot cross Docker's bridge network and advertises the container IP
  and port rather than the published host port; pass `--no-advertise` on
  bridged containers or use `--network host`.
- **Downloading cores.** Mount a writable directory owned by `10001:10001`
  (`sudo chown 10001:10001 "$HOME/flare-cores"`), pass `--core-cache /cores`
  (plus `--trust-store` and `--token-file` as needed), and see
  [published cores](cli-design.md#downloading-published-cores).
- **`io_uring` and locked memory.** Disk-backed embedding tables and disk
  prefix-cache offload require seccomp permission for `io_uring_setup`,
  `io_uring_enter`, and `io_uring_register` (for example
  `selene-manager/deploy/seccomp-io-uring.json`), a writable `10001:10001`
  prefix-cache disk bind mount, and `--ulimit memlock=-1:-1` for pinned
  transfer storage.

## Debian package

`flare-inference` installs `/usr/bin/flare` (serving, host-agent, Orbit, and
`flare code` commands) on Ubuntu 24.04 (`amd64` and `arm64`; ARM64 includes RoCE for DGX
Spark). The package name avoids colliding with Ubuntu's `flare` game package;
the installed command is `flare`.

Download `flare-linux-amd64.deb` or `flare-linux-arm64.deb` from GitHub Releases
(or build from source below), then install it for the host architecture:

```sh
sudo apt install ./flare-linux-ARCH.deb
flare --help
```

Replace `ARCH` with `amd64` or `arm64`.

### Self-hosted signed APT repository

No official Flare APT repository host or release signing key fingerprint is
published yet. If you host your own signed APT index generated by
`packaging/apt_repo.py` under `<APT_BASE_URL>`, install your signing keyring
and configure an APT source entry with `signed-by`:

```sh
(
  set -eu
  EXPECTED_FPR="<40-HEX-PRIMARY-KEY-FINGERPRINT>"
  tmp_key=$(mktemp)
  trap 'rm -f "$tmp_key"' EXIT
  curl -fsSL "<APT_BASE_URL>/flare-archive-keyring.gpg" -o "$tmp_key"
  # Require gpg inspection to succeed and match exactly one expected primary key BEFORE installing:
  gpg_out=$(gpg --batch --with-colons --show-keys "$tmp_key")
  actual_fprs=$(printf '%s\n' "$gpg_out" | awk -F: '$1=="pub"{p=1} $1=="fpr" && p{print $10; p=0}')
  if [ "$actual_fprs" != "$EXPECTED_FPR" ]; then
    echo "keyring fingerprint mismatch: got '$actual_fprs'" >&2
    exit 1
  fi
  sudo install -Dm644 "$tmp_key" /etc/apt/keyrings/flare-archive-keyring.gpg
  printf 'deb [signed-by=/etc/apt/keyrings/flare-archive-keyring.gpg] %s noble main\n' \
    "<APT_BASE_URL>" | sudo tee /etc/apt/sources.list.d/flare.list >/dev/null
  sudo apt update
  sudo apt install flare-inference
  flare --help
)
```

### Debian upgrades and agent updates

Installation and upgrades do not create or restart services and do not update
`~/.local/lib/flare-agent/flare`. Paired agents that advertise `HELLO.self_update`
can be upgraded directly from official GitHub Releases via `flare orbit update`
([remote agent updates](orbit.md#phase-2-workflows-discovery-fabric-check-prepare-apply-and-update)).
To refresh an agent locally from the installed `.deb` binary (or bootstrap an
agent predating `HELLO.self_update`), stop groups served by the agent and rerun
`/usr/bin/flare agent install` (re-passing `--listen` if customized) to refresh
the binary and restart the systemd user service while preserving identities and
caches; restart saved groups explicitly and confirm `command -v flare` resolves
to `/usr/bin/flare`
([agent setup and pairing](orbit.md#agent-setup-and-pairing)).

### Building Debian packages and signed indexes

Build from a clean committed checkout (uncommitted changes cannot be recorded
in `/usr/share/doc/flare-inference/build-info`) with Docker Buildx:

```sh
./scripts/build_deb.sh --maintainer 'Release Maintainer <maintainer@example.org>'
```

If Docker is not installed, Ubuntu provides it in the `docker.io` and
`docker-buildx` packages. The user running the script needs access to the Docker
daemon; otherwise the build stops with `permission denied while trying to connect
to the docker API`. Membership in the `docker` group grants that access and is
equivalent to root access on the host.

Without `--version`, the package version is `0.0.0~git<timestamp>.<commit>-1`,
which `apt` treats as older than any release version. Pass `--version` to upgrade
an installed release package. The option sets only the package version;
`flare --version` reports the version in `flare-cli/Cargo.toml`.

The builder compiles locked Cargo dependencies with `--profile dist` in Ubuntu 24.04 (Rust 1.94.1)
and writes the root-owned `.deb` with license notices under `dist/debian/`
(`--output`, `--version` optional). Running compilation and `dpkg-shlibdeps`
inside Ubuntu 24.04 prevents host NVIDIA OFED from raising minimum library
versions; ARM64 adds `ibverbs-providers`. Set `DOCKER_HOST=ssh://HOST` to build
natively on a remote target architecture while writing the `.deb` locally.

`packaging/apt_repo.py` builds, GPG-signs, and verifies a multi-architecture
(`amd64`, `arm64`) `noble`/`main` APT repository from `.deb` packages using
only the Python standard library and `gpg`/`gpgv`:

```sh
python3 packaging/apt_repo.py build \
  --output dist/apt \
  --existing dist/apt-previous \
  --suite noble --component main --architectures amd64,arm64 \
  --gpg-private-key-file /path/to/release-signing.key \
  --gpg-passphrase-env APT_GPG_PASSPHRASE \
  dist/debian/flare-linux-amd64.deb dist/debian/flare-linux-arm64.deb

python3 packaging/apt_repo.py verify dist/apt --suite noble --component main
```

When signing with `--existing`, `build` authenticates the prior repository
against the active signing key and imports only its indexed `pool/` `.deb`
files, failing closed on signature mismatch, tampered packages, unindexed
orphan pool files, or conflicting bytes. It emits deterministic `Packages`, `Packages.gz`, `Packages.xz`, and
`Release` metadata (when `--source-date-epoch` is set without `--valid-days`)
plus `Release.gpg`,
`InRelease`, `flare-archive-keyring.asc`, and `flare-archive-keyring.gpg`,
self-verifies in a staging directory, and publishes via staged backup-and-swap
with rollback. Pass `--unsigned` only for local unsigned testing; `verify`
requires valid `gpgv` signatures unless `--allow-unsigned` is passed (pass
`--keyring PATH` to pin publisher identity).
