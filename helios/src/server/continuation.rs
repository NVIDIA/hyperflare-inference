/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Stateless HMAC-SHA256-authenticated continuation handles (`continuation_token`).
//!
//! Encodes a compact 71-byte binary payload (95 base64url ASCII characters, strictly
//! under 96 bytes) referencing an exact `PrefixKey` and aligned hash-block bucket in
//! Helios/Selene without storing any server-side session database (`store: false`).
//!
//! Wire layout (71 bytes raw -> 95 bytes base64url unpadded):
//! - `version` (1 B): format version (`1`)
//! - `core_identity[0..8]` (8 B): first 8 bytes of loaded core identity
//! - `prefix_key[0..32]` (32 B): `prefix_key.digest` (16 B) || `bucket_digest` (16 B)
//! - `consumed_tokens` (4 B, big-endian `u32`): exact checkpoint token length (> 0)
//! - `last_token_id` (4 B, big-endian `u32`): last token at the continuation boundary
//! - `core_params_hash` (6 B): truncated SHA-256 of canonical resolved core parameters
//! - `tag` (16 B): truncated RFC 2104 HMAC-SHA256 over bytes `[0..55]`

use base64::Engine;
use sha2::{Digest, Sha256};

use crate::{
    AdmissionError, Error, Result,
    cache::PrefixKey,
    model::{CoreParameters, contract::canonical_core_parameter},
    scheduler::{ContinuationHandle, ContinuationSpec},
};

pub const CONTINUATION_TOKEN_VERSION: u8 = 1;
pub const CONTINUATION_FLAG_ENDED_AT_EOS: u8 = 1 << 0;
pub const CONTINUATION_FLAG_REASONING_OPEN: u8 = 1 << 1;
const CONTINUATION_KNOWN_FLAGS: u8 =
    CONTINUATION_FLAG_ENDED_AT_EOS | CONTINUATION_FLAG_REASONING_OPEN;
pub const CONTINUATION_PAYLOAD_BYTES: usize = 55;
pub const CONTINUATION_TAG_BYTES: usize = 16;
pub const CONTINUATION_RAW_BYTES: usize = CONTINUATION_PAYLOAD_BYTES + CONTINUATION_TAG_BYTES;
pub const CONTINUATION_MAX_ENCODED_BYTES: usize = 95;

const CORE_PARAMS_DOMAIN: &[u8] = b"flare-continuation-params-v1\0";
const HMAC_DOMAIN: &[u8] = b"flare-continuation-mac-v1\0";

/// 256-bit secret key authenticating stateless continuation tokens for a server or cluster.
#[derive(Clone)]
pub struct ContinuationKey([u8; 32]);

impl std::fmt::Debug for ContinuationKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("ContinuationKey([redacted])")
    }
}

impl ContinuationKey {
    /// Construct a key from explicit 32-byte cluster key material.
    pub const fn from_bytes(bytes: [u8; 32]) -> Self {
        Self(bytes)
    }

    /// Parse a 64-hex-character 256-bit cluster key.
    pub fn from_hex(hex: &str) -> Result<Self> {
        let trimmed = hex.trim();
        if trimmed.len() != 64 || !trimmed.is_ascii() {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "continuation key must be 64 hexadecimal characters (32 bytes)",
            ));
        }
        let mut bytes = [0u8; 32];
        let raw = trimmed.as_bytes();
        for i in 0..32 {
            let hi = (raw[2 * i] as char).to_digit(16);
            let lo = (raw[2 * i + 1] as char).to_digit(16);
            match (hi, lo) {
                (Some(h), Some(l)) => bytes[i] = ((h << 4) | l) as u8,
                _ => {
                    return Err(Error::admission(
                        AdmissionError::Invalid,
                        "continuation key must contain valid hexadecimal characters",
                    ));
                }
            }
        }
        if bytes == [0u8; 32] {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "continuation key must not be all zeros",
            ));
        }
        Ok(Self(bytes))
    }

    /// Generate a fresh per-process key from OS randomness.
    pub(super) fn generate_random() -> Result<Self> {
        use ring::rand::{SecureRandom, SystemRandom};
        let mut key = [0; 32];
        SystemRandom::new()
            .fill(&mut key)
            .map_err(|_| Error::from("cannot generate continuation key"))?;
        Ok(Self(key))
    }

    #[cfg(test)]
    pub(crate) fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }
}

/// Verified payload decoded from an authenticated `continuation_token`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ContinuationAnchor {
    pub prefix_key: PrefixKey,
    pub bucket_digest: [u8; 16],
    pub last_token_id: u32,
    pub core_params_hash: [u8; 6],
    pub flags: u8,
}

impl ContinuationAnchor {
    pub fn ended_at_eos(&self) -> bool {
        (self.flags & CONTINUATION_FLAG_ENDED_AT_EOS) != 0
    }

    pub fn reasoning_open(&self) -> bool {
        (self.flags & CONTINUATION_FLAG_REASONING_OPEN) != 0
    }

    pub fn into_spec(self) -> ContinuationSpec {
        ContinuationSpec {
            key: self.prefix_key,
            bucket_digest: self.bucket_digest,
            last_token_id: self.last_token_id,
        }
    }
}

/// RFC 2104 HMAC-SHA256 over `domain || message`.
fn hmac_sha256(key: &[u8; 32], message: &[u8]) -> [u8; 32] {
    let mut ipad = [0x36u8; 64];
    let mut opad = [0x5cu8; 64];
    for (i, &b) in key.iter().enumerate() {
        ipad[i] ^= b;
        opad[i] ^= b;
    }
    let mut inner = Sha256::new();
    inner.update(ipad);
    inner.update(HMAC_DOMAIN);
    inner.update(message);
    let inner_digest = inner.finalize();

    let mut outer = Sha256::new();
    outer.update(opad);
    outer.update(inner_digest);
    outer.finalize().into()
}

/// Constant-time 16-byte MAC comparison.
#[inline]
fn constant_time_eq_16(a: &[u8; 16], b: &[u8; 16]) -> bool {
    let mut diff = 0u8;
    for i in 0..16 {
        diff |= a[i] ^ b[i];
    }
    std::hint::black_box(diff) == 0
}

/// Compute a 6-byte domain-separated digest of canonical resolved core parameters.
pub fn core_params_hash(resolved: &CoreParameters) -> [u8; 6] {
    let mut hasher = Sha256::new();
    hasher.update(CORE_PARAMS_DOMAIN);
    for (name, &value) in resolved {
        let canonical = canonical_core_parameter(value);
        hasher.update((name.len() as u64).to_le_bytes());
        hasher.update(name.as_bytes());
        hasher.update(canonical.to_bits().to_le_bytes());
    }
    let digest = hasher.finalize();
    let mut out = [0u8; 6];
    out.copy_from_slice(&digest[..6]);
    out
}

/// Encode and HMAC-authenticate a completed continuation handle into a `<96-byte` base64url token.
pub fn encode_token(
    key: &ContinuationKey,
    core_identity: &[u8; 32],
    core_params_digest: [u8; 6],
    handle: ContinuationHandle,
) -> Result<String> {
    if handle.flags & !(CONTINUATION_FLAG_ENDED_AT_EOS | CONTINUATION_FLAG_REASONING_OPEN) != 0 {
        return Err(Error::admission(
            AdmissionError::Invalid,
            "continuation handle contains unsupported flags",
        ));
    }
    let consumed = u32::try_from(handle.consumed_tokens).map_err(|_| {
        Error::admission(
            AdmissionError::Invalid,
            "continuation token consumed_tokens exceeds u32 range",
        )
    })?;
    if consumed == 0 || handle.prefix_key.consumed_tokens != handle.consumed_tokens {
        return Err(Error::admission(
            AdmissionError::Invalid,
            "continuation token requires a nonempty checkpoint prefix",
        ));
    }
    let flags = handle.flags & CONTINUATION_KNOWN_FLAGS;
    let mut raw = [0u8; CONTINUATION_RAW_BYTES];
    raw[0] = (CONTINUATION_TOKEN_VERSION & 0x0F) | (flags << 4);
    raw[1..9].copy_from_slice(&core_identity[..8]);
    raw[9..25].copy_from_slice(&handle.prefix_key.digest);
    raw[25..41].copy_from_slice(&handle.bucket_digest);
    raw[41..45].copy_from_slice(&consumed.to_be_bytes());
    raw[45..49].copy_from_slice(&handle.last_token_id.to_be_bytes());
    raw[49..55].copy_from_slice(&core_params_digest);
    let mac = hmac_sha256(&key.0, &raw[..CONTINUATION_PAYLOAD_BYTES]);
    raw[CONTINUATION_PAYLOAD_BYTES..].copy_from_slice(&mac[..CONTINUATION_TAG_BYTES]);
    let encoded = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(raw);
    debug_assert_eq!(encoded.len(), CONTINUATION_MAX_ENCODED_BYTES);
    Ok(encoded)
}

/// Decode and cryptographically verify a base64url `continuation_token`.
pub fn decode_and_verify(
    token: &str,
    key: &ContinuationKey,
    expected_core_identity: &[u8; 32],
    expected_core_params_hash: [u8; 6],
) -> Result<ContinuationAnchor> {
    let invalid = |msg: &'static str| Error::admission(AdmissionError::Invalid, msg);
    if token.is_empty() || token.len() > CONTINUATION_MAX_ENCODED_BYTES {
        return Err(invalid("invalid continuation_token encoding"));
    }
    let bytes = base64::engine::general_purpose::URL_SAFE_NO_PAD
        .decode(token.as_bytes())
        .map_err(|_| invalid("invalid continuation_token base64url encoding"))?;
    if bytes.len() != CONTINUATION_RAW_BYTES {
        return Err(invalid("invalid continuation_token length"));
    }
    // Verify HMAC-SHA256 in constant time before inspecting any payload fields.
    let expected_mac = hmac_sha256(&key.0, &bytes[..CONTINUATION_PAYLOAD_BYTES]);
    let mut expected_tag = [0u8; CONTINUATION_TAG_BYTES];
    expected_tag.copy_from_slice(&expected_mac[..CONTINUATION_TAG_BYTES]);
    let mut provided_tag = [0u8; CONTINUATION_TAG_BYTES];
    provided_tag.copy_from_slice(&bytes[CONTINUATION_PAYLOAD_BYTES..]);
    if !constant_time_eq_16(&expected_tag, &provided_tag) {
        return Err(invalid("continuation_token authentication failed"));
    }
    let version = bytes[0] & 0x0F;
    let flags = bytes[0] >> 4;
    if version != CONTINUATION_TOKEN_VERSION || (flags & !CONTINUATION_KNOWN_FLAGS) != 0 {
        return Err(invalid("unsupported continuation_token version or flags"));
    }
    if bytes[1..9] != expected_core_identity[..8] {
        return Err(invalid(
            "continuation_token does not match the loaded model core identity",
        ));
    }
    let mut params_hash = [0u8; 6];
    params_hash.copy_from_slice(&bytes[49..55]);
    if params_hash != expected_core_params_hash {
        return Err(invalid(
            "continuation_token core parameters do not match this request",
        ));
    }
    let consumed_tokens = u32::from_be_bytes([bytes[41], bytes[42], bytes[43], bytes[44]]);
    if consumed_tokens == 0 {
        return Err(invalid("continuation_token has zero consumed tokens"));
    }
    let last_token_id = u32::from_be_bytes([bytes[45], bytes[46], bytes[47], bytes[48]]);
    let mut prefix_digest = [0u8; 16];
    prefix_digest.copy_from_slice(&bytes[9..25]);
    let mut bucket_digest = [0u8; 16];
    bucket_digest.copy_from_slice(&bytes[25..41]);
    Ok(ContinuationAnchor {
        prefix_key: PrefixKey {
            consumed_tokens: u64::from(consumed_tokens),
            digest: prefix_digest,
        },
        bucket_digest,
        last_token_id,
        core_params_hash: params_hash,
        flags,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_handle() -> ContinuationHandle {
        ContinuationHandle {
            prefix_key: PrefixKey {
                consumed_tokens: 4096,
                digest: [0xA5; 16],
            },
            bucket_digest: [0x5A; 16],
            consumed_tokens: 4096,
            last_token_id: 42,
            flags: CONTINUATION_FLAG_ENDED_AT_EOS,
        }
    }

    #[test]
    fn continuation_token_roundtrip_is_under_96_bytes_and_preserves_exact_fields() {
        let key = ContinuationKey::from_bytes([0x11; 32]);
        let core_id = [0x22; 32];
        let params_hash = [1, 2, 3, 4, 5, 6];
        let handle = sample_handle();
        let token = encode_token(&key, &core_id, params_hash, handle).unwrap();
        assert!(
            token.len() < 96,
            "encoded continuation_token must be <96 bytes, got {}",
            token.len()
        );
        assert_eq!(token.len(), CONTINUATION_MAX_ENCODED_BYTES);
        let decoded = decode_and_verify(&token, &key, &core_id, params_hash).unwrap();
        assert_eq!(decoded.prefix_key, handle.prefix_key);
        assert_eq!(decoded.bucket_digest, handle.bucket_digest);
        assert_eq!(decoded.last_token_id, handle.last_token_id);
        assert_eq!(decoded.core_params_hash, params_hash);
    }

    #[test]
    fn continuation_token_rejects_tampering_wrong_key_wrong_core_and_wrong_params() {
        let key = ContinuationKey::from_bytes([0x11; 32]);
        let other_key = ContinuationKey::from_bytes([0x99; 32]);
        let core_id = [0x22; 32];
        let other_core_id = [0x33; 32];
        let params_hash = [1, 2, 3, 4, 5, 6];
        let other_params = [1, 2, 3, 4, 5, 7];
        let token = encode_token(&key, &core_id, params_hash, sample_handle()).unwrap();

        assert!(decode_and_verify(&token, &other_key, &core_id, params_hash).is_err());
        assert!(decode_and_verify(&token, &key, &other_core_id, params_hash).is_err());
        assert!(decode_and_verify(&token, &key, &core_id, other_params).is_err());

        let raw = base64::engine::general_purpose::URL_SAFE_NO_PAD
            .decode(token.as_bytes())
            .unwrap();
        for byte_idx in 0..raw.len() {
            let mut tampered = raw.clone();
            tampered[byte_idx] ^= 0x01;
            let tampered_tok =
                base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(&tampered);
            assert!(
                decode_and_verify(&tampered_tok, &key, &core_id, params_hash).is_err(),
                "bit flip at byte {byte_idx} must be rejected"
            );
        }

        assert!(decode_and_verify("", &key, &core_id, params_hash).is_err());
        assert!(decode_and_verify("not-valid-base64!!!", &key, &core_id, params_hash).is_err());
        assert!(decode_and_verify(&token[..token.len() - 4], &key, &core_id, params_hash).is_err());
    }

    #[test]
    fn random_keys_are_distinct_and_non_zero() {
        let k1 = ContinuationKey::generate_random().unwrap();
        let k2 = ContinuationKey::generate_random().unwrap();
        assert_ne!(k1.as_bytes(), &[0u8; 32]);
        assert_ne!(k1.as_bytes(), k2.as_bytes());
    }

    #[test]
    fn continuation_flags_roundtrip_and_reject_unknown_bits() {
        let key = ContinuationKey::from_bytes([0x11; 32]);
        let core_id = [0x22; 32];
        let params_hash = [1, 2, 3, 4, 5, 6];

        let mut eos_handle = sample_handle();
        eos_handle.flags = CONTINUATION_FLAG_ENDED_AT_EOS;
        let tok_eos = encode_token(&key, &core_id, params_hash, eos_handle).unwrap();
        assert!(tok_eos.len() < 96);
        let dec_eos = decode_and_verify(&tok_eos, &key, &core_id, params_hash).unwrap();
        assert!(dec_eos.ended_at_eos());
        assert!(!dec_eos.reasoning_open());

        let mut reasoning_handle = sample_handle();
        reasoning_handle.flags = CONTINUATION_FLAG_REASONING_OPEN;
        let tok_r = encode_token(&key, &core_id, params_hash, reasoning_handle).unwrap();
        let dec_r = decode_and_verify(&tok_r, &key, &core_id, params_hash).unwrap();
        assert!(!dec_r.ended_at_eos());
        assert!(dec_r.reasoning_open());

        let mut bad_handle = sample_handle();
        bad_handle.flags = 0x04;
        assert!(encode_token(&key, &core_id, params_hash, bad_handle).is_err());
    }

    #[test]
    fn continuation_key_from_hex_validates_exact_32_byte_key() {
        let hex = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
        let key = ContinuationKey::from_hex(hex).unwrap();
        assert_eq!(key.as_bytes()[0], 0x01);
        assert_eq!(key.as_bytes()[7], 0xef);
        assert!(ContinuationKey::from_hex("0123").is_err());
        assert!(ContinuationKey::from_hex(&"00".repeat(32)).is_err());
        assert!(ContinuationKey::from_hex(&"zz".repeat(32)).is_err());
    }
}
