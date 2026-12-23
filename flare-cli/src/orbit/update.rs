/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! GitHub Release resolution and Linux CLI archive extraction for `flare orbit update`.

use std::io::Read;
use std::time::Duration;

use flate2::read::GzDecoder;
use serde::Deserialize;

use super::{Failure, constant_time_equal, hex, sha256, unhex32};

/// Default GitHub REST API base URL.
pub const DEFAULT_GITHUB_API_BASE: &str = "https://api.github.com";

const METADATA_TIMEOUT: Duration = Duration::from_secs(30);
const DOWNLOAD_TIMEOUT: Duration = Duration::from_secs(300);
const MAX_ARCHIVE_BYTES: u64 = 512 * 1024 * 1024;
const MAX_BINARY_BYTES: u64 = 512 * 1024 * 1024;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReleaseInfo {
    pub tag_name: String,
    pub version: String,
    pub assets: Vec<ReleaseAsset>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReleaseAsset {
    pub name: String,
    pub download_url: String,
    pub digest: Option<String>,
    pub size: Option<u64>,
}

#[derive(Deserialize)]
struct GitHubRelease {
    tag_name: String,
    #[serde(default)]
    assets: Vec<GitHubAsset>,
}

#[derive(Deserialize)]
struct GitHubAsset {
    name: String,
    browser_download_url: String,
    #[serde(default)]
    digest: Option<String>,
    #[serde(default)]
    size: Option<u64>,
}

/// Validate an `OWNER/REPO` GitHub repository identifier.
pub fn validate_repo(repo: &str) -> Result<(&str, &str), Failure> {
    let trimmed = repo.trim();
    let Some((owner, name)) = trimmed.split_once('/') else {
        return Err(format!("invalid GitHub repository {repo:?}: expected OWNER/REPO").into());
    };
    let valid_segment = |segment: &str| {
        !segment.is_empty()
            && segment != "."
            && segment != ".."
            && !segment.contains('/')
            && segment
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'_'))
    };
    if !valid_segment(owner) || !valid_segment(name) {
        return Err(format!("invalid GitHub repository {repo:?}: expected OWNER/REPO").into());
    }
    Ok((owner, name))
}

/// Normalize a user-supplied release tag or version (for example `0.2.0` -> `v0.2.0`).
pub fn normalize_tag(version: &str) -> Result<String, Failure> {
    let trimmed = version.trim();
    if trimmed.is_empty()
        || trimmed.contains("..")
        || !trimmed
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'_' | b'+'))
    {
        return Err(format!("invalid release version {version:?}").into());
    }
    if trimmed.as_bytes()[0].is_ascii_digit() {
        Ok(format!("v{trimmed}"))
    } else {
        Ok(trimmed.to_owned())
    }
}

/// Strip a leading `v` from a version tag when followed by a digit (for example `v0.2.0` -> `0.2.0`).
pub fn strip_version_prefix(tag: &str) -> &str {
    match tag.strip_prefix('v') {
        Some(rest) if rest.as_bytes().first().is_some_and(u8::is_ascii_digit) => rest,
        _ => tag,
    }
}

/// Map a node's `(os, arch)` tuple to the GitHub Release archive name published by `.github/workflows/release.yml`.
pub fn asset_name_for_platform(os: &str, arch: &str) -> Result<&'static str, Failure> {
    match (os, arch) {
        ("linux", "x86_64") => Ok("flare-linux-amd64.tgz"),
        ("linux", "aarch64") => Ok("flare-linux-arm64.tgz"),
        _ => Err(format!("no published Linux agent archive for {os}/{arch}").into()),
    }
}

/// Parse `flare --version` output (`flare <VERSION>`).
pub fn parse_flare_version_output(stdout: &str) -> Result<String, Failure> {
    let trimmed = stdout.trim();
    let version = trimmed
        .strip_prefix("flare ")
        .map(str::trim)
        .filter(|v| !v.is_empty())
        .ok_or_else(|| format!("unexpected `flare --version` output: {trimmed:?}"))?;
    Ok(version.to_owned())
}

fn http_agent(timeout: Duration, https_only: bool) -> ureq::Agent {
    ureq::Agent::config_builder()
        .https_only(https_only)
        .timeout_global(Some(timeout))
        .build()
        .into()
}

fn user_agent() -> String {
    format!("flare/{}", env!("CARGO_PKG_VERSION"))
}

/// Resolve release metadata from a configurable GitHub API base URL.
pub fn fetch_release_from(
    api_base: &str,
    repo: &str,
    version: Option<&str>,
) -> Result<ReleaseInfo, Failure> {
    let (owner, name) = validate_repo(repo)?;
    let base = api_base.trim_end_matches('/');
    let url = match version {
        Some(ver) => {
            let tag = normalize_tag(ver)?;
            format!("{base}/repos/{owner}/{name}/releases/tags/{tag}")
        }
        None => format!("{base}/repos/{owner}/{name}/releases/latest"),
    };
    let agent = http_agent(METADATA_TIMEOUT, base.starts_with("https://"));
    let mut response = agent
        .get(&url)
        .header("User-Agent", &user_agent())
        .header("Accept", "application/vnd.github+json")
        .call()
        .map_err(|error| match error {
            ureq::Error::StatusCode(404) => match version {
                Some(ver) => format!("GitHub release {ver:?} not found in {owner}/{name}"),
                None => format!("no published GitHub release found in {owner}/{name}"),
            },
            other => format!("failed to query GitHub release metadata at {url}: {other}"),
        })?;
    let release: GitHubRelease = response
        .body_mut()
        .read_json()
        .map_err(|e| format!("invalid GitHub release metadata from {url}: {e}"))?;
    if release.tag_name.trim().is_empty() {
        return Err(format!("GitHub release metadata from {url} lacks tag_name").into());
    }
    let version = strip_version_prefix(release.tag_name.trim()).to_owned();
    let assets = release
        .assets
        .into_iter()
        .map(|asset| ReleaseAsset {
            name: asset.name,
            download_url: asset.browser_download_url,
            digest: asset.digest,
            size: asset.size,
        })
        .collect();
    Ok(ReleaseInfo {
        tag_name: release.tag_name,
        version,
        assets,
    })
}

impl ReleaseInfo {
    /// Locate the release asset for `(os, arch)`.
    pub fn asset_for_platform(&self, os: &str, arch: &str) -> Result<&ReleaseAsset, Failure> {
        let expected_name = asset_name_for_platform(os, arch)?;
        self.assets
            .iter()
            .find(|asset| asset.name == expected_name)
            .ok_or_else(|| {
                format!(
                    "release {} does not contain asset {}",
                    self.tag_name, expected_name
                )
                .into()
            })
    }
}

/// Download a release `.tgz` asset, verify its official GitHub download URL (when using the
/// default API base) and SHA-256 digest when present, and extract and architecture-check
/// `flare/flare`.
pub(crate) fn download_and_extract_binary_for_base(
    api_base: &str,
    asset: &ReleaseAsset,
    expected_os: &str,
    expected_arch: &str,
) -> Result<Vec<u8>, Failure> {
    if api_base == DEFAULT_GITHUB_API_BASE {
        let required_prefix = format!(
            "https://github.com/{}/releases/download/",
            crate::cli::DEFAULT_RELEASE_REPO
        );
        if !asset.download_url.starts_with(&required_prefix) {
            return Err(format!(
                "refusing release asset {} from unexpected download URL {}",
                asset.name, asset.download_url
            )
            .into());
        }
    }
    if let Some(size) = asset.size
        && size > MAX_ARCHIVE_BYTES
    {
        return Err(format!(
            "release asset {} size ({size} bytes) exceeds {MAX_ARCHIVE_BYTES}-byte limit",
            asset.name
        )
        .into());
    }
    let agent = http_agent(DOWNLOAD_TIMEOUT, api_base.starts_with("https://"));
    let mut response = agent
        .get(&asset.download_url)
        .header("User-Agent", &user_agent())
        .header("Accept", "application/octet-stream")
        .call()
        .map_err(|e| format!("failed to download {}: {e}", asset.name))?;
    let mut archive = Vec::new();
    let mut reader = response
        .body_mut()
        .as_reader()
        .take(MAX_ARCHIVE_BYTES + 1);
    reader
        .read_to_end(&mut archive)
        .map_err(|e| format!("failed reading {}: {e}", asset.name))?;
    if archive.len() as u64 > MAX_ARCHIVE_BYTES {
        return Err(format!(
            "release asset {} exceeds {MAX_ARCHIVE_BYTES}-byte limit",
            asset.name
        )
        .into());
    }
    if let Some(expected_digest) = asset.digest.as_deref() {
        verify_asset_digest(&asset.name, &archive, expected_digest)?;
    }
    extract_flare_binary_from_tgz(&archive, expected_os, expected_arch)
}

fn verify_asset_digest(name: &str, bytes: &[u8], digest: &str) -> Result<(), Failure> {
    let Some(expected_hex) = digest.strip_prefix("sha256:") else {
        return Ok(());
    };
    let expected = unhex32(expected_hex)
        .map_err(|e| format!("invalid sha256 digest on release asset {name}: {e}"))?;
    let actual = sha256(bytes);
    if !constant_time_equal(&actual, &expected) {
        return Err(format!(
            "release asset {name} SHA-256 mismatch: expected {}, got {}",
            expected_hex,
            hex(&actual)
        )
        .into());
    }
    Ok(())
}

/// Extract `flare/flare` from a gzip-compressed POSIX tar archive and verify its ELF architecture.
pub fn extract_flare_binary_from_tgz(
    archive: &[u8],
    expected_os: &str,
    expected_arch: &str,
) -> Result<Vec<u8>, Failure> {
    let mut decoder = GzDecoder::new(archive);
    let mut header = [0u8; 512];
    let mut gnu_long_name: Option<String> = None;

    loop {
        if !read_full_block(&mut decoder, &mut header)? {
            break;
        }
        if header.iter().all(|&b| b == 0) {
            break;
        }
        verify_tar_checksum(&header)?;
        let size = parse_tar_octal(&header[124..136])?;
        let typeflag = header[156];
        let padded_size = size
            .checked_add(511)
            .ok_or("tar entry size overflow")?
            / 512
            * 512;

        if typeflag == b'L' {
            if size > 64 * 1024 {
                return Err("tar GNU longname entry exceeds 64 KiB".into());
            }
            let mut raw = vec![0u8; size as usize];
            decoder.read_exact(&mut raw)?;
            discard_exact(&mut decoder, padded_size - size)?;
            let end = raw.iter().position(|&b| b == 0).unwrap_or(raw.len());
            gnu_long_name = Some(String::from_utf8_lossy(&raw[..end]).into_owned());
            continue;
        }

        let entry_path = if let Some(long) = gnu_long_name.take() {
            long
        } else {
            let name = c_str_field(&header[0..100]);
            let prefix = c_str_field(&header[345..500]);
            if prefix.is_empty() {
                name.to_owned()
            } else {
                format!("{prefix}/{name}")
            }
        };

        let normalized = entry_path.trim_start_matches("./");
        let is_regular = typeflag == 0 || typeflag == b'0';
        if is_regular && normalized == "flare/flare" {
            if size == 0 || size > MAX_BINARY_BYTES {
                return Err(format!(
                    "extracted flare/flare size ({size} bytes) is out of bounds"
                )
                .into());
            }
            let mut binary = vec![0u8; size as usize];
            decoder.read_exact(&mut binary)?;
            validate_elf_binary(&binary, expected_os, expected_arch)?;
            return Ok(binary);
        }

        discard_exact(&mut decoder, padded_size)?;
    }

    Err("release archive does not contain regular file flare/flare".into())
}

fn read_full_block(reader: &mut impl Read, buf: &mut [u8; 512]) -> Result<bool, Failure> {
    let mut read = 0;
    while read < buf.len() {
        let n = reader.read(&mut buf[read..])?;
        if n == 0 {
            if read == 0 {
                return Ok(false);
            }
            return Err("truncated tar header in release archive".into());
        }
        read += n;
    }
    Ok(true)
}

fn discard_exact(reader: &mut impl Read, mut remaining: u64) -> Result<(), Failure> {
    let mut scratch = [0u8; 8192];
    while remaining > 0 {
        let chunk = (remaining as usize).min(scratch.len());
        let n = reader.read(&mut scratch[..chunk])?;
        if n == 0 {
            return Err("truncated tar entry in release archive".into());
        }
        remaining -= n as u64;
    }
    Ok(())
}

fn c_str_field(bytes: &[u8]) -> &str {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    std::str::from_utf8(&bytes[..end]).unwrap_or("")
}

fn parse_tar_octal(field: &[u8]) -> Result<u64, Failure> {
    if field.first().copied() == Some(0x80) {
        let mut value = 0u64;
        for &b in &field[1..] {
            value = value
                .checked_shl(8)
                .ok_or("tar binary size overflow")?
                | u64::from(b);
        }
        return Ok(value);
    }
    let text = c_str_field(field).trim();
    if text.is_empty() {
        return Ok(0);
    }
    u64::from_str_radix(text, 8).map_err(|e| format!("invalid tar octal field {text:?}: {e}").into())
}

fn verify_tar_checksum(header: &[u8; 512]) -> Result<(), Failure> {
    let stored = parse_tar_octal(&header[148..156])?;
    let mut unsigned_sum = 0u64;
    let mut signed_sum = 0i64;
    for (index, &byte) in header.iter().enumerate() {
        let value = if (148..156).contains(&index) {
            b' '
        } else {
            byte
        };
        unsigned_sum += u64::from(value);
        signed_sum += i64::from(value as i8);
    }
    if stored != unsigned_sum && stored as i64 != signed_sum {
        return Err("corrupt tar header checksum in release archive".into());
    }
    Ok(())
}

/// Verify that a Linux binary is a 64-bit little-endian ELF matching `expected_arch`.
pub fn validate_elf_binary(
    bytes: &[u8],
    expected_os: &str,
    expected_arch: &str,
) -> Result<(), Failure> {
    if expected_os != "linux" {
        return Err(format!("unsupported agent OS {expected_os:?}").into());
    }
    if bytes.len() < 20 || &bytes[0..4] != b"\x7fELF" {
        return Err("extracted flare/flare is not an ELF executable".into());
    }
    if bytes[4] != 2 || bytes[5] != 1 {
        return Err("extracted flare/flare is not a 64-bit little-endian ELF executable".into());
    }
    let expected_machine: u16 = match expected_arch {
        "x86_64" => 62,  // EM_X86_64
        "aarch64" => 183, // EM_AARCH64
        _ => return Err(format!("unsupported Linux architecture {expected_arch:?}").into()),
    };
    let actual_machine = u16::from_le_bytes([bytes[18], bytes[19]]);
    if actual_machine != expected_machine {
        return Err(format!(
            "extracted flare/flare ELF architecture mismatch: expected {expected_arch} (e_machine={expected_machine}), got e_machine={actual_machine}"
        )
        .into());
    }
    Ok(())
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use flate2::Compression;
    use flate2::write::GzEncoder;
    use std::io::Write;
    use std::net::TcpListener;
    use std::thread;

    pub(crate) fn fake_elf(arch: &str, payload: &[u8]) -> Vec<u8> {
        let mut bytes = vec![0u8; 64];
        bytes[0..4].copy_from_slice(b"\x7fELF");
        bytes[4] = 2; // 64-bit
        bytes[5] = 1; // little-endian
        let machine: u16 = match arch {
            "x86_64" => 62,
            "aarch64" => 183,
            other => panic!("unsupported test arch {other}"),
        };
        bytes[18..20].copy_from_slice(&machine.to_le_bytes());
        bytes.extend_from_slice(payload);
        bytes
    }

    pub(crate) fn build_tgz(entries: &[(&str, &[u8])]) -> Vec<u8> {
        let mut tar = Vec::new();
        for (path, content) in entries {
            let mut header = [0u8; 512];
            let name_bytes = path.as_bytes();
            header[..name_bytes.len()].copy_from_slice(name_bytes);
            header[100..107].copy_from_slice(b"0000755");
            header[108..115].copy_from_slice(b"0000000");
            header[116..123].copy_from_slice(b"0000000");
            let size_octal = format!("{:011o}", content.len());
            header[124..135].copy_from_slice(size_octal.as_bytes());
            header[136..147].copy_from_slice(b"00000000000");
            header[148..156].fill(b' ');
            header[156] = b'0';
            header[257..263].copy_from_slice(b"ustar\0");
            header[263..265].copy_from_slice(b"00");
            let checksum: u32 = header.iter().map(|&b| u32::from(b)).sum();
            let checksum_octal = format!("{checksum:06o}\0 ");
            header[148..156].copy_from_slice(checksum_octal.as_bytes());
            tar.extend_from_slice(&header);
            tar.extend_from_slice(content);
            let rem = content.len() % 512;
            if rem != 0 {
                tar.resize(tar.len() + (512 - rem), 0);
            }
        }
        tar.resize(tar.len() + 1024, 0);
        let mut encoder = GzEncoder::new(Vec::new(), Compression::default());
        encoder.write_all(&tar).unwrap();
        encoder.finish().unwrap()
    }

    #[test]
    fn repo_and_tag_validation() {
        assert_eq!(
            validate_repo("NVIDIA/hyperflare-inference").unwrap(),
            ("NVIDIA", "hyperflare-inference")
        );
        assert!(validate_repo("invalid").is_err());
        assert!(validate_repo("a/b/c").is_err());
        assert!(validate_repo("../evil").is_err());
        assert_eq!(normalize_tag("0.2.0").unwrap(), "v0.2.0");
        assert_eq!(normalize_tag("v0.2.0").unwrap(), "v0.2.0");
        assert!(normalize_tag("v0.2.0/../x").is_err());
        assert_eq!(strip_version_prefix("v1.2.3"), "1.2.3");
        assert_eq!(strip_version_prefix("1.2.3"), "1.2.3");
    }

    #[test]
    fn extract_flare_binary_validates_path_and_elf_arch() {
        let elf = fake_elf("aarch64", b"payload-arm64");
        let tgz = build_tgz(&[("flare/LICENSE", b"Apache-2.0"), ("flare/flare", &elf)]);
        let extracted = extract_flare_binary_from_tgz(&tgz, "linux", "aarch64").unwrap();
        assert_eq!(extracted, elf);
        let err = extract_flare_binary_from_tgz(&tgz, "linux", "x86_64")
            .unwrap_err()
            .to_string();
        assert!(err.contains("architecture mismatch"), "got: {err}");
    }

    #[test]
    fn extract_flare_binary_handles_pax_headers() {
        let elf = fake_elf("x86_64", b"payload-pax");
        let pax_payload = b"22 mtime=1766530000.5\n";
        let mut tar = Vec::new();
        // PAX extended header entry (typeflag 'x') as emitted by Python tarfile default format.
        let mut pax_header = [0u8; 512];
        let pax_name = b"PaxHeader/flare";
        pax_header[..pax_name.len()].copy_from_slice(pax_name);
        pax_header[100..107].copy_from_slice(b"0000644");
        pax_header[108..115].copy_from_slice(b"0000000");
        pax_header[116..123].copy_from_slice(b"0000000");
        let pax_size = format!("{:011o}", pax_payload.len());
        pax_header[124..135].copy_from_slice(pax_size.as_bytes());
        pax_header[136..147].copy_from_slice(b"00000000000");
        pax_header[148..156].fill(b' ');
        pax_header[156] = b'x';
        pax_header[257..263].copy_from_slice(b"ustar\0");
        pax_header[263..265].copy_from_slice(b"00");
        let checksum: u32 = pax_header.iter().map(|&b| u32::from(b)).sum();
        let checksum_octal = format!("{checksum:06o}\0 ");
        pax_header[148..156].copy_from_slice(checksum_octal.as_bytes());
        tar.extend_from_slice(&pax_header);
        tar.extend_from_slice(pax_payload);
        tar.resize(tar.len() + (512 - pax_payload.len() % 512), 0);

        let mut file_header = [0u8; 512];
        let name_bytes = b"flare/flare";
        file_header[..name_bytes.len()].copy_from_slice(name_bytes);
        file_header[100..107].copy_from_slice(b"0000755");
        file_header[108..115].copy_from_slice(b"0000000");
        file_header[116..123].copy_from_slice(b"0000000");
        let size_octal = format!("{:011o}", elf.len());
        file_header[124..135].copy_from_slice(size_octal.as_bytes());
        file_header[136..147].copy_from_slice(b"00000000000");
        file_header[148..156].fill(b' ');
        file_header[156] = b'0';
        file_header[257..263].copy_from_slice(b"ustar\0");
        file_header[263..265].copy_from_slice(b"00");
        let checksum: u32 = file_header.iter().map(|&b| u32::from(b)).sum();
        let checksum_octal = format!("{checksum:06o}\0 ");
        file_header[148..156].copy_from_slice(checksum_octal.as_bytes());
        tar.extend_from_slice(&file_header);
        tar.extend_from_slice(&elf);
        let rem = elf.len() % 512;
        if rem != 0 {
            tar.resize(tar.len() + (512 - rem), 0);
        }
        tar.resize(tar.len() + 1024, 0);
        let mut encoder = GzEncoder::new(Vec::new(), Compression::default());
        encoder.write_all(&tar).unwrap();
        let tgz = encoder.finish().unwrap();

        let extracted = extract_flare_binary_from_tgz(&tgz, "linux", "x86_64").unwrap();
        assert_eq!(extracted, elf);
    }

    #[test]
    fn fetch_release_and_download_verify_sha256() {
        let elf = fake_elf("x86_64", b"flare-release-bytes");
        let tgz = build_tgz(&[("flare/flare", &elf)]);
        let digest = format!("sha256:{}", hex(&sha256(&tgz)));

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let tgz_clone = tgz.clone();
        let digest_clone = digest.clone();
        let server = thread::spawn(move || {
            for _ in 0..2 {
                let (mut stream, _) = listener.accept().unwrap();
                let mut req = [0u8; 4096];
                let n = stream.read(&mut req).unwrap();
                let request_line = String::from_utf8_lossy(&req[..n]);
                if request_line.starts_with("GET /repos/NVIDIA/hyperflare-inference/releases/latest")
                {
                    let body = serde_json::json!({
                        "tag_name": "v0.4.2",
                        "assets": [{
                            "name": "flare-linux-amd64.tgz",
                            "browser_download_url": format!("http://{addr}/download/flare-linux-amd64.tgz"),
                            "digest": digest_clone,
                            "size": tgz_clone.len(),
                        }]
                    })
                    .to_string();
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        body.len(),
                        body
                    );
                    stream.write_all(resp.as_bytes()).unwrap();
                } else {
                    let head = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/gzip\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        tgz_clone.len()
                    );
                    stream.write_all(head.as_bytes()).unwrap();
                    stream.write_all(&tgz_clone).unwrap();
                }
            }
        });

        let release = fetch_release_from(
            &format!("http://{addr}"),
            crate::cli::DEFAULT_RELEASE_REPO,
            None,
        )
        .unwrap();
        assert_eq!(release.tag_name, "v0.4.2");
        assert_eq!(release.version, "0.4.2");
        let asset = release.asset_for_platform("linux", "x86_64").unwrap();
        let downloaded = download_and_extract_binary_for_base(
            &format!("http://{addr}"),
            asset,
            "linux",
            "x86_64",
        )
        .unwrap();
        assert_eq!(downloaded, elf);
        server.join().unwrap();

        // Corrupt digest is rejected.
        let mut bad_asset = asset.clone();
        bad_asset.digest = Some(format!("sha256:{}", "00".repeat(32)));
        let err = verify_asset_digest(&bad_asset.name, &tgz, bad_asset.digest.as_deref().unwrap())
            .unwrap_err()
            .to_string();
        assert!(err.contains("SHA-256 mismatch"), "got: {err}");
    }
}
