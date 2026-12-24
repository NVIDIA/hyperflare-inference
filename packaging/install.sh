#!/bin/sh
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Standalone installer for NVIDIA Hyperflare (Flare) on Linux (amd64, arm64).
# Installs a verified release archive into a versioned user directory with
# install.json metadata so Flare can manage standalone background updates.

set -eu

DEFAULT_REPO="NVIDIA/hyperflare-inference"
DEFAULT_RELEASE_BASE_URL="https://github.com/${DEFAULT_REPO}/releases"

VERSION=""
INSTALL_DIR=""
BIN_DIR=""
AUTO_UPDATE="true"
UNINSTALL="false"
RELEASE_BASE_URL="${DEFAULT_RELEASE_BASE_URL}"

usage() {
    cat <<'EOF'
Usage: install.sh [OPTIONS]

Install or upgrade Flare from official GitHub Releases without root privileges.

Options:
  --version VERSION        Install a specific release version (for example v0.8.0 or 0.8.0)
  --install-dir DIR        Installation root (default: ${XDG_DATA_HOME:-$HOME/.local/share}/flare)
  --bin-dir DIR            Directory for the flare symlink (default: $HOME/.local/bin)
  --no-auto-update         Record auto_update=false in install.json
  --uninstall              Remove the standalone installation and symlink (preserves config and caches)
  --release-base-url URL   Override the release download base URL (for testing)
  -h, --help               Show this help text
EOF
}

die() {
    printf 'error: %s\n' "$*" >&2
    exit 1
}

need_cmd() {
    if ! command -v "$1" >/dev/null 2>&1; then
        die "required command '$1' was not found on PATH"
    fi
}

json_escape() {
    printf '%s' "$1" | sed -e 's/\\/\\\\/g' -e 's/"/\\"/g'
}

validate_version_arg() {
    val="$1"
    if [ -z "$val" ]; then
        die "--version requires a non-empty value"
    fi
    case "$val" in
        *..* | */* | *\\* | *[!\.A-Za-z0-9_+-]*)
            die "invalid release version: $val"
            ;;
    esac
}

normalize_tag() {
    val="$1"
    case "$val" in
        [0-9]*)
            printf 'v%s' "$val"
            ;;
        *)
            printf '%s' "$val"
            ;;
    esac
}

strip_v_prefix() {
    val="$1"
    case "$val" in
        v[0-9]*)
            printf '%s' "${val#v}"
            ;;
        *)
            printf '%s' "$val"
            ;;
    esac
}

curl_fetch() {
    url="$1"
    shift
    case "$url" in
        https://*)
            curl --proto '=https' --tlsv1.2 -fsSL "$@" "$url"
            ;;
        http://*)
            curl -fsSL "$@" "$url"
            ;;
        *)
            die "unsupported URL scheme: $url"
            ;;
    esac
}

resolve_latest_tag() {
    latest_url="${RELEASE_BASE_URL%/}/latest"
    case "$latest_url" in
        https://*)
            effective=$(curl --proto '=https' --tlsv1.2 -fsSLI -o /dev/null -w '%{url_effective}' "$latest_url") \
                || die "failed to resolve latest release from $latest_url"
            ;;
        http://*)
            effective=$(curl -fsSLI -o /dev/null -w '%{url_effective}' "$latest_url") \
                || die "failed to resolve latest release from $latest_url"
            ;;
        *)
            die "unsupported URL scheme: $latest_url"
            ;;
    esac
    case "$effective" in
        */tag/*)
            tag="${effective##*/tag/}"
            tag="${tag%%\?*}"
            tag="${tag%%\#*}"
            tag="${tag%/}"
            ;;
        *)
            die "latest release URL '$latest_url' did not redirect to a release tag (got '$effective')"
            ;;
    esac
    validate_version_arg "$tag"
    printf '%s' "$tag"
}

sha256_file() {
    file="$1"
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$file" | awk '{print tolower($1)}'
    elif command -v shasum >/dev/null 2>&1; then
        shasum -a 256 "$file" | awk '{print tolower($1)}'
    elif command -v openssl >/dev/null 2>&1; then
        openssl dgst -sha256 "$file" | awk '{print tolower($NF)}'
    else
        die "need sha256sum, shasum, or openssl to verify download checksum"
    fi
}

lookup_sha256() {
    sums_file="$1"
    asset_name="$2"
    expected=$(awk -v target="$asset_name" '
        {
            hash = tolower($1)
            name = $2
            sub(/^\*/, "", name)
            sub(/^\.\//, "", name)
            if (name == target) {
                print hash
                found = 1
                exit 0
            }
        }
        END {
            if (!found) exit 1
        }
    ' "$sums_file") || die "SHA256SUMS does not contain an entry for $asset_name"
    case "$expected" in
        *[!0-9a-f]*)
            die "invalid SHA-256 digest in SHA256SUMS for $asset_name"
            ;;
    esac
    if [ "${#expected}" -ne 64 ]; then
        die "invalid SHA-256 digest length in SHA256SUMS for $asset_name"
    fi
    printf '%s' "$expected"
}

while [ $# -gt 0 ]; do
    case "$1" in
        --version)
            [ $# -ge 2 ] || die "--version requires an argument"
            VERSION="$2"
            shift 2
            ;;
        --version=*)
            VERSION="${1#--version=}"
            shift
            ;;
        --install-dir)
            [ $# -ge 2 ] || die "--install-dir requires an argument"
            INSTALL_DIR="$2"
            shift 2
            ;;
        --install-dir=*)
            INSTALL_DIR="${1#--install-dir=}"
            shift
            ;;
        --bin-dir)
            [ $# -ge 2 ] || die "--bin-dir requires an argument"
            BIN_DIR="$2"
            shift 2
            ;;
        --bin-dir=*)
            BIN_DIR="${1#--bin-dir=}"
            shift
            ;;
        --no-auto-update)
            AUTO_UPDATE="false"
            shift
            ;;
        --uninstall)
            UNINSTALL="true"
            shift
            ;;
        --release-base-url)
            [ $# -ge 2 ] || die "--release-base-url requires an argument"
            RELEASE_BASE_URL="$2"
            shift 2
            ;;
        --release-base-url=*)
            RELEASE_BASE_URL="${1#--release-base-url=}"
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            die "unknown option: $1 (run with --help for usage)"
            ;;
    esac
done

[ -n "${HOME:-}" ] || die "HOME is not set"

abspath() {
    target="$1"
    case "$target" in
        /*) ;;
        *) target="$(pwd -P)/${target}" ;;
    esac
    if [ -d "$target" ]; then
        (cd "$target" && pwd -P)
        return
    fi
    tail=""
    skip=0
    probe="$target"
    while [ ! -d "$probe" ]; do
        base=$(basename "$probe")
        parent=$(dirname "$probe")
        if [ "$parent" = "$probe" ]; then
            break
        fi
        case "$base" in
            .|"")
                ;;
            ..)
                skip=$((skip + 1))
                ;;
            *)
                if [ "$skip" -gt 0 ]; then
                    skip=$((skip - 1))
                elif [ -n "$tail" ]; then
                    tail="${base}/${tail}"
                else
                    tail="$base"
                fi
                ;;
        esac
        probe="$parent"
    done
    while [ "$skip" -gt 0 ]; do
        parent=$(dirname "$probe")
        if [ "$parent" = "$probe" ]; then
            break
        fi
        probe="$parent"
        skip=$((skip - 1))
    done
    probe_abs=$(cd "$probe" && pwd -P)
    if [ -n "$tail" ]; then
        printf '%s/%s\n' "${probe_abs%/}" "$tail"
    else
        printf '%s\n' "$probe_abs"
    fi
}

acquire_update_lock() {
    lock_path="${INSTALL_DIR%/}/.update.lock"
    if command -v flock >/dev/null 2>&1; then
        exec 9>"$lock_path"
        if ! flock -n 9; then
            die "another Flare update or install is in progress (lock held: ${lock_path})"
        fi
    fi
}

if [ -z "$INSTALL_DIR" ]; then
    data_home="${XDG_DATA_HOME:-$HOME/.local/share}"
    INSTALL_DIR="${data_home%/}/flare"
fi
if [ -z "$BIN_DIR" ]; then
    BIN_DIR="${HOME%/}/.local/bin"
fi
INSTALL_DIR=$(abspath "$INSTALL_DIR")
BIN_DIR=$(abspath "$BIN_DIR")

if [ "$UNINSTALL" = "true" ]; then
    if [ -d "$INSTALL_DIR" ]; then
        install_meta="${INSTALL_DIR%/}/install.json"
        if [ ! -f "$install_meta" ] || ! grep -Eq '"method"[[:space:]]*:[[:space:]]*"installer"' "$install_meta"; then
            die "refusing to remove ${INSTALL_DIR}: missing installer install.json (method=installer)"
        fi
        acquire_update_lock
    fi
    bin_link="${BIN_DIR%/}/flare"
    if [ -L "$bin_link" ]; then
        target=$(readlink "$bin_link" || true)
        norm_target=""
        case "$target" in
            /*) norm_target=$(abspath "$target") ;;
            "") ;;
            *) norm_target=$(abspath "${BIN_DIR%/}/${target}") ;;
        esac
        case "$norm_target" in
            "${INSTALL_DIR%/}/"*)
                rm -f "$bin_link"
                printf 'Removed %s\n' "$bin_link"
                ;;
            *)
                printf 'Skipped %s (points to %s, outside %s)\n' "$bin_link" "$target" "$INSTALL_DIR"
                ;;
        esac
    fi
    if [ -d "$INSTALL_DIR" ]; then
        rm -rf "$INSTALL_DIR"
        printf 'Removed %s\n' "$INSTALL_DIR"
    else
        printf 'Nothing to remove at %s\n' "$INSTALL_DIR"
    fi
    printf 'Configuration (~/.config/flare) and caches were preserved.\n'
    exit 0
fi

os=$(uname -s)
if [ "$os" != "Linux" ]; then
    die "unsupported OS '$os' (this installer supports Linux; on Windows 11 use install.ps1)"
fi

machine=$(uname -m)
case "$machine" in
    x86_64|amd64)
        arch="amd64"
        ;;
    aarch64|arm64)
        arch="arm64"
        ;;
    *)
        die "unsupported CPU architecture '$machine' (supported: x86_64, aarch64)"
        ;;
esac

need_cmd curl
need_cmd tar
need_cmd awk
need_cmd sed
need_cmd mktemp

if [ -n "$VERSION" ]; then
    validate_version_arg "$VERSION"
    tag=$(normalize_tag "$VERSION")
else
    tag=$(resolve_latest_tag)
fi
resolved_version=$(strip_v_prefix "$tag")
asset="flare-linux-${arch}.tgz"
download_base="${RELEASE_BASE_URL%/}/download/${tag}"

tmp_dir=$(mktemp -d "${TMPDIR:-/tmp}/flare-install.XXXXXX")
cleanup() {
    rm -rf "$tmp_dir"
}
trap cleanup EXIT INT TERM

printf 'Installing Flare %s (%s)...\n' "$resolved_version" "$asset"

sums_path="${tmp_dir}/SHA256SUMS"
archive_path="${tmp_dir}/${asset}"
curl_fetch "${download_base}/SHA256SUMS" -o "$sums_path" \
    || die "failed to download ${download_base}/SHA256SUMS"
curl_fetch "${download_base}/${asset}" -o "$archive_path" \
    || die "failed to download ${download_base}/${asset}"

expected_sha=$(lookup_sha256 "$sums_path" "$asset")
actual_sha=$(sha256_file "$archive_path")
if [ "$actual_sha" != "$expected_sha" ]; then
    die "SHA-256 mismatch for ${asset}: expected ${expected_sha}, got ${actual_sha}"
fi

mkdir -p "${INSTALL_DIR}/versions" "$BIN_DIR"
acquire_update_lock

previous_target=""
if [ -L "${INSTALL_DIR}/current" ]; then
    previous_target=$(readlink "${INSTALL_DIR}/current" || true)
    previous_target="${previous_target#versions/}"
fi

extract_dir="${tmp_dir}/extract"
mkdir -p "$extract_dir"
tar -xzf "$archive_path" -C "$extract_dir"

if [ ! -f "${extract_dir}/flare/flare" ] || [ -L "${extract_dir}/flare/flare" ]; then
    die "archive ${asset} does not contain regular executable flare/flare"
fi
chmod 0755 "${extract_dir}/flare/flare"

reported=$("${extract_dir}/flare/flare" --version 2>&1) \
    || die "downloaded flare --version failed: $reported"
if [ "$reported" != "flare ${resolved_version}" ]; then
    die "downloaded binary reported '${reported}'; expected 'flare ${resolved_version}'"
fi

stage_dir="${INSTALL_DIR}/versions/.staging-${resolved_version}-$$"
rm -rf "$stage_dir"
mv "${extract_dir}/flare" "$stage_dir"

version_dir="${INSTALL_DIR}/versions/${resolved_version}"
replaced_dir=""
if [ -e "$version_dir" ]; then
    replaced_dir="${INSTALL_DIR}/versions/.replaced-${resolved_version}-$$"
    rm -rf "$replaced_dir"
    mv "$version_dir" "$replaced_dir"
fi
mv "$stage_dir" "$version_dir"

tmp_current="${INSTALL_DIR}/.current.$$"
rm -f "$tmp_current"
ln -s "versions/${resolved_version}" "$tmp_current"
mv -Tf "$tmp_current" "${INSTALL_DIR}/current"

bin_link="${BIN_DIR%/}/flare"
tmp_bin_link="${BIN_DIR%/}/.flare.link.$$"
rm -f "$tmp_bin_link"
ln -s "${INSTALL_DIR}/current/flare" "$tmp_bin_link"
mv -Tf "$tmp_bin_link" "$bin_link"

if [ -n "$replaced_dir" ] && [ -d "$replaced_dir" ]; then
    rm -rf "$replaced_dir"
fi

# Keep the active version and the immediately previous version on disk so
# running servers retain their files and one-step rollback stays local.
for existing in "${INSTALL_DIR}/versions"/*; do
    [ -e "$existing" ] || continue
    base=$(basename "$existing")
    if [ "$base" = "$resolved_version" ] || [ "$base" = "$previous_target" ]; then
        continue
    fi
    rm -rf "$existing"
done

esc_root=$(json_escape "$INSTALL_DIR")
esc_bin=$(json_escape "$bin_link")
esc_ver=$(json_escape "$resolved_version")
esc_repo=$(json_escape "$DEFAULT_REPO")
tmp_install_json="${INSTALL_DIR}/.install.json.$$"
cat >"$tmp_install_json" <<EOF
{
  "schema_version": 1,
  "method": "installer",
  "repo": "${esc_repo}",
  "install_root": "${esc_root}",
  "bin_link": "${esc_bin}",
  "auto_update": ${AUTO_UPDATE},
  "installed_version": "${esc_ver}"
}
EOF
mv -f "$tmp_install_json" "${INSTALL_DIR}/install.json"

# Clear any stale background-swap notice after an explicit installer run.
rm -f "${INSTALL_DIR}/update-state.json"

printf 'Installed Flare %s to %s\n' "$resolved_version" "$bin_link"

case ":${PATH:-}:" in
    *":${BIN_DIR%/}:"*)
        ;;
    *)
        printf '\nAdd %s to your PATH:\n' "${BIN_DIR%/}"
        printf '  export PATH="%s:$PATH"\n' "${BIN_DIR%/}"
        ;;
esac

if [ -x "${HOME%/}/.local/lib/flare-agent/flare" ]; then
    printf '\nNote: an Orbit agent is installed at %s.\n' "${HOME%/}/.local/lib/flare-agent/flare"
    printf 'Refresh a local agent with `flare agent install`.\n'
fi
