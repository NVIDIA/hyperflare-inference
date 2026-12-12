#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

: "${PACKAGE_VERSION:?package version is required}"
: "${SOURCE_COMMIT:?source commit is required}"
: "${SOURCE_DATE_EPOCH:?source timestamp is required}"
: "${PACKAGE_MAINTAINER:?maintainer name and email are required}"

if [[ ! "$SOURCE_DATE_EPOCH" =~ ^[0-9]+$ ]]; then
    printf 'SOURCE_DATE_EPOCH must be a non-negative integer.\n' >&2
    exit 2
fi
if [[ ! "$PACKAGE_MAINTAINER" =~ ^[^\<\>]+\ \<[^\<\>\ ]+@[^\<\>\ ]+\>$ || "$PACKAGE_MAINTAINER" == *$'\n'* || "$PACKAGE_MAINTAINER" == *$'\r'* ]]; then
    printf 'PACKAGE_MAINTAINER must be a single-line Name <email> value.\n' >&2
    exit 2
fi
dpkg --validate-version "$PACKAGE_VERSION"

flare_binary=$(readlink -f -- "${FLARE_BINARY:-flare-cli/target/release/flare}")
if [[ ! -f "$flare_binary" ]]; then
    printf 'Flare binary not found: %s\n' "$flare_binary" >&2
    exit 1
fi
output_dir=${OUTPUT_DIR:-/out}
mkdir -p "$output_dir"
output_dir=$(cd -- "$output_dir" && pwd)

third_party_dir=
if [[ -n "${THIRD_PARTY_DIR:-}" ]]; then
    third_party_dir=$(cd -- "$THIRD_PARTY_DIR" && pwd)
    for required in rust/README.md rust-standard-library/version.txt; do
        if [[ ! -s "$third_party_dir/$required" ]]; then
            printf 'Pre-collected third-party directory lacks %s: %s\n' "$required" "$third_party_dir" >&2
            exit 1
        fi
    done
fi

rustc_version=${RUSTC_VERSION:-$(rustc --version)}
arch=$(dpkg --print-architecture)
stage=$(mktemp -d)
shlib_work=$(mktemp -d)
trap 'rm -rf -- "$stage" "$shlib_work"' EXIT
chmod 0755 "$stage"

install -Dm755 "$flare_binary" "$stage/usr/bin/flare"
docs="$stage/usr/share/doc/flare-inference"
install -Dm644 packaging/debian/copyright "$docs/copyright"
install -m644 LICENSE NOTICE THIRD_PARTY_NOTICES.md "$docs/"

install -d "$docs/licenses"
shopt -s nullglob
license_txts=(helios/licenses/*.txt)
shopt -u nullglob
if ((${#license_txts[@]} == 0)); then
    printf 'No helios/licenses/*.txt notice files found.\n' >&2
    exit 1
fi
for license_file in "${license_txts[@]}"; do
    if [[ ! -s "$license_file" ]]; then
        printf 'License notice file is empty: %s\n' "$license_file" >&2
        exit 1
    fi
done
install -m644 "${license_txts[@]}" "$docs/licenses/"

install -m644 packaging/debian/README "$docs/README.Debian"
install -Dm644 packaging/debian/lintian-overrides "$stage/usr/share/lintian/overrides/flare-inference"
install -Dm644 packaging/debian/flare.1 "$stage/usr/share/man/man1/flare.1"
gzip -n -9 "$stage/usr/share/man/man1/flare.1"

if [[ -n "$third_party_dir" ]]; then
    install -d "$docs/third_party"
    cp -a "$third_party_dir"/. "$docs/third_party/"
    chmod -R u+rwX,go+rX,go-w "$docs/third_party"
else
    python3 packaging/debian/licenses.py "$docs/third_party/rust"
fi

printf 'Source-Commit: %s\nRust: %s\n' "$SOURCE_COMMIT" "$rustc_version" > "$docs/build-info"
date_text=$(date -u -d "@$SOURCE_DATE_EPOCH" -R)
cat > "$docs/changelog.Debian" <<EOF
flare-inference ($PACKAGE_VERSION) noble; urgency=medium

  * Native Flare serving, agent, and Orbit commands.
    Source revision: $SOURCE_COMMIT.

 -- $PACKAGE_MAINTAINER  $date_text
EOF
gzip -n -9 "$docs/changelog.Debian"

# dpkg-shlibdeps reads the Ubuntu build image's symbol versions, not the
# builder host's NVIDIA OFED packages. Run in a temporary directory so the
# source checkout is never mutated.
mkdir -p "$shlib_work/debian"
printf 'Source: flare-inference\n\nPackage: flare-inference\nArchitecture: any\n' > "$shlib_work/debian/control"
dependencies=$(cd "$shlib_work" && dpkg-shlibdeps -O -e"$stage/usr/bin/flare")
dependencies=${dependencies#shlibs:Depends=}
depends_list=()
if [[ -n "$dependencies" ]]; then
    depends_list+=("$dependencies")
fi
if [[ "$arch" == arm64 ]]; then
    depends_list+=("ibverbs-providers")
fi
depends_list+=("ca-certificates")
depends=""
for dep in "${depends_list[@]}"; do
    depends+="${depends:+, }$dep"
done

installed_size=$(du -sk "$stage/usr" | cut -f1)
mkdir -p "$stage/DEBIAN"
cat > "$stage/DEBIAN/control" <<EOF
Package: flare-inference
Version: $PACKAGE_VERSION
Architecture: $arch
Maintainer: $PACKAGE_MAINTAINER
Installed-Size: $installed_size
Depends: $depends
Section: utils
Priority: optional
Homepage: https://github.com/NVIDIA/spark-local-inference
Description: native inference server for prepared Flare model packages
 Runs prepared CUDA graphs on supported NVIDIA GPUs. Includes the Flare
 command, the host agent, and Orbit multi-host management. ARM64 builds
 include the RoCE transport for DGX Spark clusters.
 .
 Requires a compatible NVIDIA driver and a separately prepared model package.
EOF
(cd "$stage" && find usr -type f -print0 | sort -z | xargs -0 md5sum > DEBIAN/md5sums)
find "$stage" -exec touch --no-dereference -d "@$SOURCE_DATE_EPOCH" '{}' +
deb_path="$output_dir/flare-inference_${PACKAGE_VERSION}_${arch}.deb"
dpkg-deb --root-owner-group -Zxz --build "$stage" "$deb_path"

# Verify that the emitted package contains the binary, docs, third-party notices,
# and every helios/licenses/*.txt file.
contents=$(dpkg-deb -c "$deb_path")
required_entries=(
    "./usr/bin/flare"
    "./usr/share/doc/flare-inference/copyright"
    "./usr/share/doc/flare-inference/LICENSE"
    "./usr/share/doc/flare-inference/NOTICE"
    "./usr/share/doc/flare-inference/THIRD_PARTY_NOTICES.md"
    "./usr/share/doc/flare-inference/README.Debian"
    "./usr/share/doc/flare-inference/build-info"
    "./usr/share/doc/flare-inference/changelog.Debian.gz"
    "./usr/share/doc/flare-inference/third_party/rust/README.md"
    "./usr/share/doc/flare-inference/third_party/rust-standard-library/version.txt"
    "./usr/share/man/man1/flare.1.gz"
)
for license_file in "${license_txts[@]}"; do
    required_entries+=("./usr/share/doc/flare-inference/licenses/$(basename -- "$license_file")")
done
for entry in "${required_entries[@]}"; do
    if ! awk -v target="$entry" '$NF == target { found = 1 } END { exit !found }' <<<"$contents"; then
        printf 'Emitted Debian package %s is missing required entry: %s\n' "$deb_path" "$entry" >&2
        exit 1
    fi
done
