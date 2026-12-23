/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! User limits select physical backing, independently of the prepared graph catalog.

use std::{fmt, num::NonZeroU64, str::FromStr};

/// The history capacity to retain in the shared physical page pool.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum KvCacheLimit {
    /// Automatic policy: `memory` on discrete and dedicated unified-memory GPUs, `shared`
    /// (`max_sequence_tokens + (active - 1) * min(max_sequence_tokens, 32,768)` tokens) on shared
    /// unified-memory workstations without `--memory-limit`, and a no-op on `zero_kv` cores.
    #[default]
    Auto,
    Memory,
    Context,
    Concurrency,
    Tokens(NonZeroU64),
}

impl FromStr for KvCacheLimit {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "auto" => Ok(Self::Auto),
            "memory" => Ok(Self::Memory),
            "context" => Ok(Self::Context),
            "concurrency" => Ok(Self::Concurrency),
            digits if digits.bytes().all(|b| b.is_ascii_digit()) => digits
                .parse::<NonZeroU64>()
                .map(Self::Tokens)
                .map_err(|_| "KV token count must be a positive 64-bit integer".into()),
            _ => Err(
                "KV cache limit must be auto, memory, context, concurrency, or a positive token count"
                    .into(),
            ),
        }
    }
}

impl fmt::Display for KvCacheLimit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Auto => "auto",
            Self::Memory => "memory",
            Self::Context => "context",
            Self::Concurrency => "concurrency",
            Self::Tokens(tokens) => return write!(f, "{tokens}"),
        })
    }
}

/// Online KV cache extension beyond device VRAM via host-backed CUDA VMM.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum KvCacheExtend {
    /// Keep all online KV pages in device memory (VRAM).
    Off,
    /// Guarded automatic extension into host-backed CUDA VMM RAM on discrete GPUs when
    /// device VRAM KV falls below the KV floor (`max(128K, 1 * max_sequence_tokens + draft)`),
    /// leaving VRAM-sufficient, integrated, and unsupported devices untouched.
    #[default]
    Auto,
    /// Explicitly extend online KV into available host-backed CUDA VMM RAM; fails
    /// startup when host-backed VMM is unavailable or on integrated devices.
    Ram,
    /// Target total online KV token capacity across device L0 and host L1
    /// (for example `512k`, `2M`, `4M`). Fails startup if the prepared virtual
    /// extent, `--kv-cache-limit`, or available host RAM cannot satisfy the target.
    Tokens(NonZeroU64),
}

impl FromStr for KvCacheExtend {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        let trimmed = value.trim();
        let invalid = || {
            "KV cache extend must be off, auto, ram, or a positive token count (512k, 2M)"
                .to_owned()
        };
        match trimmed.to_ascii_lowercase().as_str() {
            "off" => return Ok(Self::Off),
            "auto" => return Ok(Self::Auto),
            "ram" => return Ok(Self::Ram),
            "" => return Err(invalid()),
            _ => {}
        }
        let (digits, multiplier) = match trimmed.as_bytes().last().copied() {
            Some(b'k' | b'K') => (&trimmed[..trimmed.len() - 1], 1_000u64),
            Some(b'm' | b'M') => (&trimmed[..trimmed.len() - 1], 1_000_000u64),
            Some(b'0'..=b'9') => (trimmed, 1u64),
            _ => return Err(invalid()),
        };
        if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
            return Err(invalid());
        }
        let count = digits
            .parse::<u64>()
            .ok()
            .and_then(|n| n.checked_mul(multiplier))
            .and_then(NonZeroU64::new)
            .ok_or_else(invalid)?;
        Ok(Self::Tokens(count))
    }
}

impl fmt::Display for KvCacheExtend {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Off => f.write_str("off"),
            Self::Auto => f.write_str("auto"),
            Self::Ram => f.write_str("ram"),
            Self::Tokens(tokens) => {
                let n = tokens.get();
                if n.is_multiple_of(1_000_000) {
                    write!(f, "{}M", n / 1_000_000)
                } else if n.is_multiple_of(1_000) {
                    write!(f, "{}k", n / 1_000)
                } else {
                    write!(f, "{n}")
                }
            }
        }
    }
}

/// A numeric memory limit (bytes, free reserve, or fraction of total memory), excluding
/// [`MemoryLimit::Greedy`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum NumericMemoryLimit {
    Bytes(u64),
    Reserve(u64),
    Fraction(f64),
}

impl NumericMemoryLimit {
    fn validate_with(self, allow_zero: bool) -> crate::Result<()> {
        match self {
            Self::Bytes(0) if !allow_zero => Err("occupied memory limit must be positive".into()),
            Self::Fraction(f)
                if !f.is_finite()
                    || if allow_zero {
                        !(0.0..=1.0).contains(&f)
                    } else {
                        !(0.0 < f && f <= 1.0)
                    } =>
            {
                Err(if allow_zero {
                    "pool memory fraction must be between zero and one"
                } else {
                    "memory fraction must be greater than zero and at most one"
                }
                .into())
            }
            _ => Ok(()),
        }
    }

    pub fn occupied_bytes(self, total: u64) -> Option<u64> {
        match self {
            Self::Bytes(bytes) => Some(bytes),
            Self::Fraction(fraction) => Some((total as f64 * fraction).floor() as u64),
            Self::Reserve(_) => None,
        }
    }

    fn parse_with(value: &str, allow_zero: bool) -> Result<Self, String> {
        let value = value.trim();
        let invalid = || {
            if allow_zero {
                "pool memory limit must be a nonnegative size (0, 12G), a reserve (-8G), or a fraction in [0, 1] (0.25)"
            } else {
                "memory limit must be greedy, a positive size (30G), a reserve (-30G), or a fraction greater than zero and at most one (0.8)"
            }
            .to_owned()
        };
        if allow_zero && value == "0" {
            return Ok(Self::Bytes(0));
        }
        let (reserve, number) = match value.strip_prefix('-') {
            Some(number) => (true, number),
            None => (false, value),
        };
        // Bare numbers are fractions. Byte sizes require a unit to avoid ambiguity at 1.
        if number.chars().any(|c| c.is_ascii_alphabetic()) {
            let bytes = crate::offload::parse_size(number).map_err(|_| invalid())?;
            if bytes == 0 && !reserve && !allow_zero {
                return Err(invalid());
            }
            Ok(if reserve {
                Self::Reserve(bytes)
            } else {
                Self::Bytes(bytes)
            })
        } else {
            let fraction = number.parse::<f64>().map_err(|_| invalid())?;
            let in_range = if allow_zero {
                (0.0..=1.0).contains(&fraction)
            } else {
                0.0 < fraction && fraction <= 1.0
            };
            if reserve
                || !number.chars().all(|c| c.is_ascii_digit() || c == '.')
                || !fraction.is_finite()
                || !in_range
            {
                return Err(invalid());
            }
            Ok(Self::Fraction(fraction))
        }
    }
}

impl fmt::Display for NumericMemoryLimit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Bytes(bytes) | Self::Reserve(bytes) => {
                if matches!(self, Self::Reserve(_)) {
                    f.write_str("-")?;
                }
                let (unit, suffix) = if *bytes >= 1 << 30 {
                    (1u64 << 30, "GiB")
                } else if *bytes >= 1 << 20 {
                    (1u64 << 20, "MiB")
                } else {
                    (1u64 << 10, "KiB")
                };
                write!(f, "{}{suffix}", *bytes as f64 / unit as f64)
            }
            Self::Fraction(fraction) => write!(f, "{fraction}"),
        }
    }
}

/// A per-device serving budget, or the memory to leave available at startup.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MemoryLimit {
    /// Use all available capacity after the core, driver and host reserves.
    Greedy,
    Bytes(u64),
    Reserve(u64),
    Fraction(f64),
}

impl From<NumericMemoryLimit> for MemoryLimit {
    fn from(limit: NumericMemoryLimit) -> Self {
        match limit {
            NumericMemoryLimit::Bytes(bytes) => Self::Bytes(bytes),
            NumericMemoryLimit::Reserve(reserve) => Self::Reserve(reserve),
            NumericMemoryLimit::Fraction(fraction) => Self::Fraction(fraction),
        }
    }
}

impl MemoryLimit {
    pub const fn numeric(self) -> Option<NumericMemoryLimit> {
        match self {
            Self::Greedy => None,
            Self::Bytes(bytes) => Some(NumericMemoryLimit::Bytes(bytes)),
            Self::Reserve(reserve) => Some(NumericMemoryLimit::Reserve(reserve)),
            Self::Fraction(fraction) => Some(NumericMemoryLimit::Fraction(fraction)),
        }
    }

    pub(super) fn validate(self) -> crate::Result<()> {
        match self.numeric() {
            None => Ok(()),
            Some(limit) => limit.validate_with(false),
        }
    }

    pub fn occupied_bytes(self, total: u64) -> Option<u64> {
        self.numeric()
            .and_then(|limit| limit.occupied_bytes(total))
    }
}

impl FromStr for MemoryLimit {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        if value.trim() == "greedy" {
            return Ok(Self::Greedy);
        }
        NumericMemoryLimit::parse_with(value, false).map(Self::from)
    }
}

impl fmt::Display for MemoryLimit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.numeric() {
            None => f.write_str("greedy"),
            Some(limit) => write!(f, "{limit}"),
        }
    }
}

/// A byte pool budget for `Capacity::DEVICE_POOL` or `AsyncTransfer` host RAM pools.
///
/// Wraps a validated [`NumericMemoryLimit`] while allowing an explicit zero (`0` or `0G`) to
/// disable the corresponding runtime byte pool and excluding [`MemoryLimit::Greedy`] and invalid
/// fractions by construction.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PoolMemoryLimit(NumericMemoryLimit);

impl PoolMemoryLimit {
    /// Construct an explicit byte ceiling (`0` disables the pool).
    pub const fn bytes(bytes: u64) -> Self {
        Self(NumericMemoryLimit::Bytes(bytes))
    }

    /// Construct a free-memory reserve subtracted from available tier memory.
    pub const fn reserve(bytes: u64) -> Self {
        Self(NumericMemoryLimit::Reserve(bytes))
    }

    /// Construct a validated fraction of total tier memory in `[0.0, 1.0]`.
    pub fn fraction(fraction: f64) -> crate::Result<Self> {
        Self::try_from(NumericMemoryLimit::Fraction(fraction))
    }

    /// Return the underlying validated numeric limit.
    pub const fn limit(self) -> NumericMemoryLimit {
        self.0
    }

    pub(super) fn validate(self) -> crate::Result<()> {
        self.0.validate_with(true)
    }

    /// Compute the upper byte cap given `available` and `total` memory for the tier.
    pub fn cap_bytes(self, available: u64, total: u64) -> u64 {
        match self.0 {
            NumericMemoryLimit::Bytes(bytes) => bytes,
            NumericMemoryLimit::Reserve(reserve) => available.saturating_sub(reserve),
            NumericMemoryLimit::Fraction(fraction) => ((total as f64) * fraction).floor().max(0.0) as u64,
        }
    }
}

impl TryFrom<NumericMemoryLimit> for PoolMemoryLimit {
    type Error = crate::Error;

    fn try_from(limit: NumericMemoryLimit) -> crate::Result<Self> {
        limit.validate_with(true)?;
        Ok(Self(limit))
    }
}

impl TryFrom<MemoryLimit> for PoolMemoryLimit {
    type Error = crate::Error;

    fn try_from(limit: MemoryLimit) -> crate::Result<Self> {
        match limit.numeric() {
            None => Err("greedy applies only to the serving memory limit".into()),
            Some(numeric) => Self::try_from(numeric),
        }
    }
}

impl FromStr for PoolMemoryLimit {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        NumericMemoryLimit::parse_with(value, true).map(Self)
    }
}

impl fmt::Display for PoolMemoryLimit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.0 {
            NumericMemoryLimit::Bytes(0) => f.write_str("0"),
            NumericMemoryLimit::Fraction(fraction) if fraction == 0.0 => f.write_str("0.0"),
            other => write!(f, "{other}"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn memory_limits_parse_and_round_trip() {
        for (text, expected) in [
            ("greedy", MemoryLimit::Greedy),
            ("30g", MemoryLimit::Bytes(30 << 30)),
            ("-30g", MemoryLimit::Reserve(30 << 30)),
            ("-0KiB", MemoryLimit::Reserve(0)),
            ("1.5GiB", MemoryLimit::Bytes(3 << 29)),
            ("0.8", MemoryLimit::Fraction(0.8)),
            ("1", MemoryLimit::Fraction(1.0)),
            ("0.001K", MemoryLimit::Bytes(1)),
        ] {
            let parsed: MemoryLimit = text.parse().unwrap();
            assert_eq!(parsed, expected);
            assert_eq!(parsed.to_string().parse::<MemoryLimit>().unwrap(), parsed);
        }
        for text in [
            "",
            "0",
            "0G",
            "-0.8",
            "1.1",
            "30",
            "NaN",
            "inf",
            "1e-1",
            "--2G",
            "2P",
            "18446744073709551616T",
        ] {
            assert!(text.parse::<MemoryLimit>().is_err(), "{text}");
        }
    }

    #[test]
    fn pool_memory_limits_allow_zero_and_compute_caps() {
        for (text, expected) in [
            ("0", PoolMemoryLimit::bytes(0)),
            ("0G", PoolMemoryLimit::bytes(0)),
            ("0.0", PoolMemoryLimit::fraction(0.0).unwrap()),
            ("12G", PoolMemoryLimit::bytes(12 << 30)),
            ("-8G", PoolMemoryLimit::reserve(8 << 30)),
        ] {
            let parsed: PoolMemoryLimit = text.parse().unwrap();
            assert_eq!(parsed, expected);
            assert_eq!(parsed.to_string().parse::<PoolMemoryLimit>().unwrap(), parsed);
            assert!(parsed.validate().is_ok());
        }
        assert_eq!(PoolMemoryLimit::bytes(0).cap_bytes(100, 200), 0);
        assert_eq!(PoolMemoryLimit::bytes(50).cap_bytes(100, 200), 50);
        assert_eq!(PoolMemoryLimit::reserve(40).cap_bytes(100, 200), 60);
        assert_eq!(PoolMemoryLimit::reserve(150).cap_bytes(100, 200), 0);
        assert_eq!(PoolMemoryLimit::fraction(0.25).unwrap().cap_bytes(100, 200), 50);
        assert_eq!(
            PoolMemoryLimit::try_from(MemoryLimit::Bytes(0)).unwrap(),
            PoolMemoryLimit::bytes(0)
        );
        assert!(PoolMemoryLimit::try_from(MemoryLimit::Greedy).is_err());
        for bad in [-0.5, 1.1, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(PoolMemoryLimit::fraction(bad).is_err(), "{bad}");
            assert!(PoolMemoryLimit::try_from(MemoryLimit::Fraction(bad)).is_err(), "{bad}");
        }
        assert!("-0.5".parse::<PoolMemoryLimit>().is_err());
        assert!("greedy".parse::<PoolMemoryLimit>().is_err());
        assert!("1.1".parse::<PoolMemoryLimit>().is_err());
    }

    #[test]
    fn kv_cache_extend_parses_and_round_trips() {
        for (text, expected) in [
            ("off", KvCacheExtend::Off),
            ("OFF", KvCacheExtend::Off),
            ("auto", KvCacheExtend::Auto),
            ("ram", KvCacheExtend::Ram),
            ("512k", KvCacheExtend::Tokens(NonZeroU64::new(512_000).unwrap())),
            ("2M", KvCacheExtend::Tokens(NonZeroU64::new(2_000_000).unwrap())),
            ("250000", KvCacheExtend::Tokens(NonZeroU64::new(250_000).unwrap())),
            ("131072", KvCacheExtend::Tokens(NonZeroU64::new(131_072).unwrap())),
        ] {
            let parsed: KvCacheExtend = text.parse().unwrap();
            assert_eq!(parsed, expected);
            assert_eq!(parsed.to_string().parse::<KvCacheExtend>().unwrap(), parsed);
        }
        for invalid in ["", "0", "0k", "0M", "-1M", "1.5M", "2G", "disk", "k", "M", "99999999999999999999M"] {
            assert!(invalid.parse::<KvCacheExtend>().is_err(), "{invalid}");
        }
    }
}
