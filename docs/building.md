# Build Flare from source on Ubuntu

Build the `flare` command from a repository checkout with tools from Ubuntu's
package repositories. To run a published build instead, see
[binary releases](packaging-and-release.md#binary-releases), which include
Debian packages. For Windows, see
[Windows serving](windows.md#build-and-test-on-windows).

Building and serving with `flare` needs neither Python packages nor the CUDA
toolkit. Preparing models has [additional requirements](model-preparation.md#environment-setup).

Choose one:

- **Run or install the binary directly:** install the build tools below and use
  Cargo.
- **Build a Debian package:** go to
  [Build a Debian package](#build-a-debian-package). Its container supplies the
  build tools.

## Install the build tools

Flare requires Rust 1.88 or later.

On Ubuntu 26.04:

```sh
sudo apt install build-essential cmake pkg-config protobuf-compiler \
  cargo rustc
```

On Ubuntu 24.04, the default `rustc` package is too old. Install a versioned
Rust package and put it first on `PATH` for the current shell:

```sh
sudo apt install build-essential cmake pkg-config protobuf-compiler \
  cargo-1.97 rustc-1.97
export PATH=/usr/lib/rust-1.97/bin:$PATH
```

On `amd64`, also install `nasm`, which libjpeg-turbo uses for its SIMD code.

If `rustup` is installed, `cargo` may resolve to its toolchain instead. Any
toolchain that meets the minimum version works. Check with `cargo --version`.

## Build

From the repository root:

```sh
cargo build --locked --release --manifest-path flare-cli/Cargo.toml
flare-cli/target/release/flare --version
```

Cargo downloads the Rust dependencies pinned in `flare-cli/Cargo.lock` from
crates.io and GitHub. A source build reports version `0.0.0` because release
builds set the version.

You can run the binary from the build directory. To install it for your user
without a Debian package:

```sh
install -D -m 755 flare-cli/target/release/flare ~/.local/bin/flare
```

If the shell cannot find `flare`, log out and back in so that `~/.local/bin` is
added to your `PATH`.

Skip this step if you install the Debian package. A copy in `~/.local/bin`
usually takes precedence over the package's `/usr/bin/flare`.

The copy also replaces the link that the
[standalone installer](packaging-and-release.md#standalone-installers-and-automatic-updates)
creates at the same path. To return to a published release, delete
`~/.local/bin/flare` and run the installer again. The installer does not
overwrite a file that it did not create.

Source builds contain no embedded publisher profiles. See
[publisher trust](signing.md) for first-use approval, and the
[serving quickstart](../QUICKSTART.md#single-machine) to run a model.

## Build a Debian package

`scripts/build_deb.sh` compiles Flare and builds a `.deb` in an Ubuntu 24.04
container. It needs Git, Docker with Buildx, and access to the Docker daemon, but
not the build tools above. Follow
[Building Debian packages](packaging-and-release.md#building-debian-packages-and-signed-indexes),
then install the result, replacing `ARCH` with `amd64` or `arm64`:

```sh
sudo apt install ./dist/debian/flare-linux-ARCH.deb
```
