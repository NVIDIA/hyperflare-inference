/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Relocation table for non-VMM (`cuMemAlloc_v2` + `cuCtxEnablePeerAccess`) execution
//! on Windows TCC devices where `cuMemAddressReserve` is unsupported.

use super::{
    driver::{Driver, Handle, TensorMap},
    format::invalid,
};
use crate::Result;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct RelocEntry {
    pub old_start: u64,
    pub old_end: u64,
    pub new_start: u64,
    /// True for purely uninitialized scratch or runtime cache allocations
    /// (`stored_bytes() == 0 && strided_destination_bytes() == 0`, e.g. activation arenas,
    /// `continuations`, `kv-*`) that legitimately hold arbitrary runtime sub-allocations
    /// at any offset.
    /// False for initialized static weight slabs so unaligned `(small_u32, hi_u32)` integer
    /// pairs inside kernel argument structs cannot collide with weight slabs near 4 GiB
    /// boundaries while 256-byte-aligned tensor sub-views (`+0x100`, `+0x1000`, `+4 GiB`)
    /// are still relocated.
    pub pure_scratch: bool,
}

#[derive(Debug, Default)]
pub(super) struct RelocMap {
    entries: Vec<RelocEntry>,
}

impl RelocMap {
    pub(super) fn from_entries(mut entries: Vec<RelocEntry>) -> Result<Self> {
        entries.retain(|e| e.old_end > e.old_start);
        entries.sort_unstable_by_key(|e| e.old_start);
        for pair in entries.windows(2) {
            if pair[0].old_end > pair[1].old_start {
                return Err(invalid(format!(
                    "overlapping recorded allocation ranges: {:#x}..{:#x} and {:#x}..{:#x}",
                    pair[0].old_start, pair[0].old_end, pair[1].old_start, pair[1].old_end
                )));
            }
        }
        Ok(Self { entries })
    }

    #[inline]
    pub(super) fn translate(&self, address: u64) -> Option<u64> {
        self.translate_checked(address, false)
    }

    #[inline]
    fn translate_checked(&self, address: u64, filter_u32_pairs: bool) -> Option<u64> {
        let idx = self.entries.partition_point(|e| e.old_start <= address);
        if idx == 0 {
            return None;
        }
        let entry = &self.entries[idx - 1];
        if address < entry.old_end {
            if filter_u32_pairs && !entry.pure_scratch {
                let lo = address & 0xffff_ffff;
                // Adjacent 32-bit integer pairs `(small_u32, hi_u32)` in kernel structs (e.g.
                // GEMM dimensions `(160, 2048)` = `0x800_0000_00a0` or `(1, 2304)` = `0x900_0000_0001`)
                // collide with static weight slabs near 4 GiB boundaries (`0x800..0x9c7 << 32`).
                // Only skip unaligned (`(lo & 0xff) != 0`) offsets in `1..=0xffff` so legitimate
                // 256 B-aligned tensor sub-views (`+0x100`, `+0x1000`, `+0x8000`) and `+4 GiB`
                // boundaries (`lo == 0`) in static weight slabs are always relocated. Pure
                // scratch/cache arenas (`pure_scratch == true`) are never filtered.
                if lo <= 0xffff && (lo & 0xff) != 0 {
                    return None;
                }
            }
            Some(entry.new_start + (address - entry.old_start))
        } else {
            None
        }
    }

    pub(super) fn relocate_slice_in_place(&self, data: &mut [u8]) -> usize {
        self.relocate_words_excluding_in_place(data, true, &[])
    }

    pub(super) fn relocate_slice_excluding_in_place(
        &self,
        data: &mut [u8],
        excluded: &[(usize, usize)],
    ) -> usize {
        self.relocate_words_excluding_in_place(data, true, excluded)
    }

    fn relocate_words_excluding_in_place(
        &self,
        data: &mut [u8],
        filter_u32_pairs: bool,
        excluded: &[(usize, usize)],
    ) -> usize {
        let mut count = 0;
        let limit = data.len().saturating_sub(7);
        let mut offset = 0;
        while offset < limit {
            let skipped = excluded
                .iter()
                .any(|&(start, end)| offset < end && offset + 8 > start);
            if !skipped {
                let value = u64::from_le_bytes(data[offset..offset + 8].try_into().unwrap());
                if let Some(mapped) = self.translate_checked(value, filter_u32_pairs) {
                    data[offset..offset + 8].copy_from_slice(&mapped.to_le_bytes());
                    count += 1;
                }
            }
            offset += 8;
        }
        count
    }

    pub(super) fn relocate_kernel_arg(&self, driver: &Driver, data: &mut [u8]) -> Result<usize> {
        self.relocate_kernel_arg_with(
            data,
            |descriptor, mapped| unsafe { (driver.tensor_map_replace)(descriptor, mapped) },
            |status| driver.check("cuTensorMapReplaceAddress", status),
        )
    }

    fn relocate_kernel_arg_with(
        &self,
        data: &mut [u8],
        mut replace_tensor_map: impl FnMut(&mut TensorMap, Handle) -> i32,
        mut check_status: impl FnMut(i32) -> Result<()>,
    ) -> Result<usize> {
        if data.len() == 8 {
            return Ok(self.relocate_words_excluding_in_place(data, false, &[]));
        }
        if data.len() == 128 {
            let value = u64::from_le_bytes(data[0..8].try_into().unwrap());
            if let Some(mapped) = self.translate(value) {
                let mut descriptor = TensorMap(data.try_into().unwrap());
                let status = replace_tensor_map(&mut descriptor, mapped as Handle);
                if status == 0 {
                    data.copy_from_slice(&descriptor.0);
                    return Ok(1);
                }
                if status != 1 {
                    check_status(status)?;
                }
                // `status == 1` (`CUDA_ERROR_INVALID_VALUE`) means `data` is not a valid
                // `CUtensorMap`; fall through to scan the entire 128-byte struct (`0..128`).
            }
            return Ok(self.relocate_words_excluding_in_place(data, true, &[]));
        }
        Ok(self.relocate_words_excluding_in_place(data, true, &[]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reloc_map_translates_strict_ranges_and_ignores_non_pointers() {
        // Include an empty range inside a valid range (filtered out by `old_end > old_start`)
        // and adjacent ranges (allowed, non-overlapping).
        let map = RelocMap::from_entries(vec![
            RelocEntry {
                old_start: 0x8000_0000_400,
                old_end: 0x8000_0000_400,
                new_start: 0x1000_0000_000,
                pure_scratch: false,
            },
            RelocEntry {
                old_start: 0x8000_0000_000,
                old_end: 0x8000_4800_000,
                new_start: 0x7f00_0000_000,
                pure_scratch: false,
            },
            RelocEntry {
                old_start: 0x8000_4800_000,
                old_end: 0x8000_5000_000,
                new_start: 0x7f05_0000_000,
                pure_scratch: false,
            },
            RelocEntry {
                old_start: 0x80b_f9c0_0000,
                old_end: 0x80c_1000_0000,
                new_start: 0x7f08_0000_000,
                pure_scratch: false,
            },
            RelocEntry {
                old_start: 0x80c_de00_0000,
                old_end: 0x80e_0000_0000,
                new_start: 0x7f20_0000_000,
                pure_scratch: true,
            },
            RelocEntry {
                old_start: 0x9af7_f200_000,
                old_end: 0x9b18_7800_000,
                new_start: 0x7f10_0000_000,
                pure_scratch: true,
            },
        ])
        .unwrap();

        // Address below lowest entry returns None; empty entry is never matched.
        assert_eq!(map.translate(0x7000_0000_000), None);
        assert_eq!(map.translate(0x1000), None);
        assert_eq!(map.translate(0x8000_0000_000), Some(0x7f00_0000_000));
        assert_eq!(map.translate(0x8000_0000_400), Some(0x7f00_0000_400));
        assert_eq!(map.translate(0x8000_4800_000), Some(0x7f05_0000_000));
        assert_eq!(map.translate(0x8000_5000_000), None);
        assert_eq!(map.translate(0x9af7_f200_000), Some(0x7f10_0000_000));
        // TMA dimension bitfields outside allocation ranges must never be rewritten
        assert_eq!(map.translate(0x9ff0_0001_fff), None);
        assert_eq!(map.translate(0x87f0_0000_003), None);
        assert_eq!(map.translate(0x9300_0000_930), None);

        // In struct / initial-state slices, unaligned `(small_u32, hi_u32)` pairs
        // (`0 < lo < 0x10000` and `(offset & 0xff) != 0`) inside static weight slabs must NOT
        // be rewritten, while 256 B-aligned sub-views (`+0x100`, `+0x1000`, `+0x8000`), `+4 GiB`
        // boundaries (`lo == 0`), exact `old_start`, `lo == 0x10000`, and all pointers in pure
        // scratch arenas ARE relocated.
        let mut buf = Vec::new();
        buf.extend_from_slice(&0x8000_0000_000u64.to_le_bytes()); // exact base of static weight -> relocate
        buf.extend_from_slice(&0x8000_0000_0a0u64.to_le_bytes()); // (160, 2048) unaligned in static weight -> IGNORE
        buf.extend_from_slice(&0x8000_0000_100u64.to_le_bytes()); // +256 B sub-view in static weight -> relocate
        buf.extend_from_slice(&0x8000_000f_fffu64.to_le_bytes()); // unaligned lo == 0xffff in static weight -> IGNORE
        buf.extend_from_slice(&0x8000_0010_001u64.to_le_bytes()); // lo == 0x10001 just past 0xffff -> relocate
        buf.extend_from_slice(&0x80c0_0000_000u64.to_le_bytes()); // +4 GiB boundary in static weight -> relocate
        buf.extend_from_slice(&0x80d0_0000_000u64.to_le_bytes()); // 4 GiB boundary in pure scratch -> relocate
        buf.extend_from_slice(&0x80d0_0008_000u64.to_le_bytes()); // low32=0x8000 in pure scratch -> relocate
        buf.extend_from_slice(&0x80d0_0000_0a0u64.to_le_bytes()); // unaligned low32 in pure scratch -> relocate
        buf.extend_from_slice(&0x9ff0_0001_fffu64.to_le_bytes()); // TMA bitfield -> IGNORE
        buf.extend_from_slice(&0x9af7_f200_000u64.to_le_bytes()); // real KV base -> relocate
        buf.extend_from_slice(&0x1234_5678u32.to_le_bytes()); // trailing 4 bytes
        let count = map.relocate_slice_in_place(&mut buf);
        assert_eq!(count, 8);
        assert_eq!(u64::from_le_bytes(buf[0..8].try_into().unwrap()), 0x7f00_0000_000);
        assert_eq!(u64::from_le_bytes(buf[8..16].try_into().unwrap()), 0x8000_0000_0a0);
        assert_eq!(u64::from_le_bytes(buf[16..24].try_into().unwrap()), 0x7f00_0000_100);
        assert_eq!(u64::from_le_bytes(buf[24..32].try_into().unwrap()), 0x8000_000f_fff);
        assert_eq!(u64::from_le_bytes(buf[32..40].try_into().unwrap()), 0x7f00_0010_001);
        assert_eq!(
            u64::from_le_bytes(buf[40..48].try_into().unwrap()),
            0x7f08_0000_000 + (0x80c0_0000_000 - 0x80b_f9c0_0000)
        );
        assert_eq!(
            u64::from_le_bytes(buf[48..56].try_into().unwrap()),
            0x7f20_0000_000 + (0x80d0_0000_000 - 0x80c_de00_0000)
        );
        assert_eq!(
            u64::from_le_bytes(buf[56..64].try_into().unwrap()),
            0x7f20_0000_000 + (0x80d0_0008_000 - 0x80c_de00_0000)
        );
        assert_eq!(
            u64::from_le_bytes(buf[64..72].try_into().unwrap()),
            0x7f20_0000_000 + (0x80d0_0000_0a0 - 0x80c_de00_0000)
        );
        assert_eq!(u64::from_le_bytes(buf[72..80].try_into().unwrap()), 0x9ff0_0001_fff);
        assert_eq!(u64::from_le_bytes(buf[80..88].try_into().unwrap()), 0x7f10_0000_000);
        assert_eq!(u32::from_le_bytes(buf[88..92].try_into().unwrap()), 0x1234_5678);

        // Excluded byte ranges (explicitly relocated fields) are left untouched while
        // uncovered inline pointers in the same blob are relocated.
        let mut mixed = Vec::new();
        mixed.extend_from_slice(&0x8000_0000_000u64.to_le_bytes()); // 0..8 excluded
        mixed.extend_from_slice(&0x8000_0000_100u64.to_le_bytes()); // 8..16 relocated
        mixed.extend_from_slice(&0x8000_0000_200u64.to_le_bytes()); // 16..24 excluded
        let mixed_count = map.relocate_slice_excluding_in_place(&mut mixed, &[(0, 8), (16, 24)]);
        assert_eq!(mixed_count, 1);
        assert_eq!(u64::from_le_bytes(mixed[0..8].try_into().unwrap()), 0x8000_0000_000);
        assert_eq!(u64::from_le_bytes(mixed[8..16].try_into().unwrap()), 0x7f00_0000_100);
        assert_eq!(u64::from_le_bytes(mixed[16..24].try_into().unwrap()), 0x8000_0000_200);

        // Short (< 8 byte) slice must never panic or relocate.
        let mut short = [0u8; 7];
        assert_eq!(map.relocate_slice_in_place(&mut short), 0);
        // Exact 8-byte slice is processed cleanly; 15-byte slice (limit == 8) stops before partial tail.
        let mut exact8 = 0x8000_0000_000u64.to_le_bytes();
        assert_eq!(map.relocate_slice_in_place(&mut exact8), 1);
        assert_eq!(u64::from_le_bytes(exact8), 0x7f00_0000_000);
        let mut slice15 = [0u8; 15];
        slice15[0..8].copy_from_slice(&0x8000_0000_000u64.to_le_bytes());
        assert_eq!(map.relocate_slice_in_place(&mut slice15), 1);
        assert_eq!(
            u64::from_le_bytes(slice15[0..8].try_into().unwrap()),
            0x7f00_0000_000
        );
    }

    #[test]
    fn reloc_map_rejects_overlapping_ranges_and_relocates_128b_structs() {
        let overlap = RelocMap::from_entries(vec![
            RelocEntry {
                old_start: 0x8000_0000_000,
                old_end: 0x8000_0200_000,
                new_start: 0x1000_0000_000,
                pure_scratch: false,
            },
            RelocEntry {
                old_start: 0x8000_0100_000,
                old_end: 0x8000_0300_000,
                new_start: 0x2000_0000_000,
                pure_scratch: false,
            },
        ]);
        assert!(overlap.is_err());

        let map = RelocMap::from_entries(vec![RelocEntry {
            old_start: 0x8000_0000_000,
            old_end: 0x8000_0100_000,
            new_start: 0x7f00_0000_000,
            pure_scratch: false,
        }])
        .unwrap();

        // 1. Valid CUtensorMap (`status == 0`): updates descriptor via driver and preserves
        // bytes 8..128 verbatim (even if bitfields happen to look like an address).
        let mut tma = vec![0u8; 128];
        tma[0..8].copy_from_slice(&0x8000_0000_100u64.to_le_bytes());
        tma[8..16].copy_from_slice(&0x8000_0000_400u64.to_le_bytes());
        let replaced = map
            .relocate_kernel_arg_with(
                &mut tma,
                |desc, mapped| {
                    desc.0[0..8].copy_from_slice(&(mapped as u64).to_le_bytes());
                    0
                },
                |_| unreachable!(),
            )
            .unwrap();
        assert_eq!(replaced, 1);
        assert_eq!(u64::from_le_bytes(tma[0..8].try_into().unwrap()), 0x7f00_0000_100);
        assert_eq!(u64::from_le_bytes(tma[8..16].try_into().unwrap()), 0x8000_0000_400);

        // 2. Non-TMA 128-byte struct whose offset 0 is NOT in the map must still relocate
        // valid pointers in bytes 8..128.
        let mut arg128 = vec![0u8; 128];
        arg128[8..16].copy_from_slice(&0x8000_0000_400u64.to_le_bytes());
        let replaced = map
            .relocate_kernel_arg_with(&mut arg128, |_, _| unreachable!(), |_| unreachable!())
            .unwrap();
        assert_eq!(replaced, 1);
        assert_eq!(
            u64::from_le_bytes(arg128[8..16].try_into().unwrap()),
            0x7f00_0000_400
        );

        // 3. Non-TMA 128-byte struct whose offset 0 is a pointer (`status == 1`) must fall
        // through and scan all 128 bytes (`0..128`), relocating valid pointers while skipping
        // unaligned `(small_u32, hi_u32)` pairs.
        let mut struct128 = vec![0u8; 128];
        struct128[0..8].copy_from_slice(&0x8000_0000_100u64.to_le_bytes());
        struct128[8..16].copy_from_slice(&0x8000_0000_400u64.to_le_bytes());
        struct128[16..24].copy_from_slice(&0x8000_0000_0a0u64.to_le_bytes());
        let replaced = map
            .relocate_kernel_arg_with(&mut struct128, |_, _| 1, |_| unreachable!())
            .unwrap();
        assert_eq!(replaced, 2);
        assert_eq!(
            u64::from_le_bytes(struct128[0..8].try_into().unwrap()),
            0x7f00_0000_100
        );
        assert_eq!(
            u64::from_le_bytes(struct128[8..16].try_into().unwrap()),
            0x7f00_0000_400
        );
        assert_eq!(
            u64::from_le_bytes(struct128[16..24].try_into().unwrap()),
            0x8000_0000_0a0
        );

        // 4. Unexpected CUDA error (`status != 0 && status != 1`) propagates cleanly.
        let mut err128 = vec![0u8; 128];
        err128[0..8].copy_from_slice(&0x8000_0000_100u64.to_le_bytes());
        assert!(
            map.relocate_kernel_arg_with(
                &mut err128,
                |_, _| 700,
                |status| Err(invalid(format!("cuda error {status}"))),
            )
            .is_err()
        );

        // 5. Standalone 8-byte pointer arg translates small offsets unfiltered.
        let mut arg8 = 0x8000_0000_0a0u64.to_le_bytes().to_vec();
        assert_eq!(
            map.relocate_kernel_arg_with(&mut arg8, |_, _| unreachable!(), |_| unreachable!())
                .unwrap(),
            1
        );
        assert_eq!(
            u64::from_le_bytes(arg8[0..8].try_into().unwrap()),
            0x7f00_0000_0a0
        );
    }
}
