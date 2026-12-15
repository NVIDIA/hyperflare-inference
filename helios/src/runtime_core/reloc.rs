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
    /// near 4 GiB boundaries (such as `0x80d_0000_8000` in `prefill512`).
    /// False for initialized static weight slabs so `(small_u32, hi_u32)` integer pairs
    /// inside kernel argument structs (including 256 B/4 KiB-aligned pairs like
    /// `(4096, 2051) = 0x803_0000_1000` and `(0, 2060) = 0x80c_0000_0000`) cannot collide
    /// with weight slabs near 4 GiB boundaries.
    pub pure_scratch: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PairFilter {
    /// Standalone 8-byte pointer arguments and 128-byte TMA descriptor bases:
    /// translate every in-range address unconditionally.
    None,
    /// Composite kernel argument structs: reject `(small_u32, hi_u32)` integer pairs
    /// (`lo <= 0xffff` away from exact `old_start`) inside static weight slabs, and
    /// require 256-byte alignment (`(lo & 0xff) == 0`) for near-4 GiB offsets inside
    /// `pure_scratch` arenas so CUDA sub-allocations (`0x80d_0000_0000`, `0x80d_0000_8000`)
    /// still relocate while unaligned `(u32, u32)` pairs do not.
    KernelStruct,
    /// `initial-state` payload spans: reject `lo <= 0xffff` away from exact `old_start`
    /// unconditionally (including `pure_scratch`), preventing `int32` index tables such as
    /// `arange(4096)` (`(2060, 2061)`..`(2502, 2503)`) from colliding with `pure_scratch`
    /// arenas (`device-115`, `continuations`, `kv-*`) while preserving exact base pointers
    /// and sub-allocation pointers with `lo > 0xffff`.
    InitialState,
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
        self.translate_checked(address, PairFilter::None)
    }

    #[inline]
    fn translate_checked(&self, address: u64, filter: PairFilter) -> Option<u64> {
        let idx = self.entries.partition_point(|e| e.old_start <= address);
        if idx == 0 {
            return None;
        }
        let entry = &self.entries[idx - 1];
        if address < entry.old_end {
            let lo = address & 0xffff_ffff;
            if lo <= 0xffff && address != entry.old_start {
                match filter {
                    PairFilter::None => {}
                    PairFilter::KernelStruct => {
                        if !entry.pure_scratch || (lo & 0xff) != 0 {
                            return None;
                        }
                    }
                    PairFilter::InitialState => return None,
                }
            }
            Some(entry.new_start + (address - entry.old_start))
        } else {
            None
        }
    }

    pub(super) fn relocate_initial_state_in_place(&self, data: &mut [u8]) -> usize {
        self.relocate_words_excluding_in_place(data, PairFilter::InitialState, &[])
    }

    pub(super) fn relocate_slice_excluding_in_place(
        &self,
        data: &mut [u8],
        excluded: &[(usize, usize)],
    ) -> usize {
        self.relocate_words_excluding_in_place(data, PairFilter::KernelStruct, excluded)
    }

    fn relocate_words_excluding_in_place(
        &self,
        data: &mut [u8],
        filter: PairFilter,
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
                if let Some(mapped) = self.translate_checked(value, filter) {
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
            return Ok(self.relocate_words_excluding_in_place(data, PairFilter::None, &[]));
        }
        if data.len() == 128 {
            // Standalone 128-byte `CUtensorMap` parameters hold the hardware descriptor in
            // bytes `0..64` (`globalAddress` at `0..8`) and often contain uninitialized export-host
            // stack/VRAM pointers in bytes `64..128`; never scan bytes `8..128`.
            let value = u64::from_le_bytes(data[0..8].try_into().unwrap());
            if let Some(mapped) = self.translate(value) {
                let mut descriptor = TensorMap(data.try_into().unwrap());
                let status = replace_tensor_map(&mut descriptor, mapped as Handle);
                if status == 0 {
                    data.copy_from_slice(&descriptor.0);
                    return Ok(1);
                }
                if status == 1 {
                    // Not a driver-validated CUtensorMap (e.g. raw TMA descriptor); patch only
                    // offset 0 and leave bytes `8..128` untouched.
                    data[0..8].copy_from_slice(&mapped.to_le_bytes());
                    return Ok(1);
                }
                check_status(status)?;
            }
            return Ok(0);
        }
        Ok(self.relocate_words_excluding_in_place(data, PairFilter::KernelStruct, &[]))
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

        // In composite kernel argument structs (`PairFilter::KernelStruct`), `(small_u32, hi_u32)`
        // pairs (`lo <= 0xffff` away from exact `old_start`) inside static weight slabs are never
        // rewritten (even when aligned), and inside `pure_scratch` arenas only 256-byte-aligned
        // near-4 GiB sub-allocations (`0x80d_0000_0000`, `0x80d_0000_8000`) are relocated while
        // unaligned `(u32, u32)` pairs like `(2060, 2061)` (`0x80d_0000_080c`) and `0xa0` are not.
        let mut buf = Vec::new();
        buf.extend_from_slice(&0x8000_0000_000u64.to_le_bytes()); // exact base of static weight -> relocate
        buf.extend_from_slice(&0x8000_0000_0a0u64.to_le_bytes()); // (160, 2048) in static weight -> IGNORE
        buf.extend_from_slice(&0x8000_0001_000u64.to_le_bytes()); // (4096, 2048) aligned pair in static weight -> IGNORE
        buf.extend_from_slice(&0x8000_000f_fffu64.to_le_bytes()); // lo == 0xffff boundary in static weight -> IGNORE
        buf.extend_from_slice(&0x8000_0010_000u64.to_le_bytes()); // lo == 0x10000 just past 0xffff -> relocate
        buf.extend_from_slice(&0x80c0_0000_000u64.to_le_bytes()); // (0, 2060) inside static weight -> IGNORE
        buf.extend_from_slice(&0x80d0_0000_000u64.to_le_bytes()); // 4 GiB boundary in pure scratch -> relocate
        buf.extend_from_slice(&0x80d0_0008_000u64.to_le_bytes()); // 256B-aligned low32=0x8000 in pure scratch -> relocate
        buf.extend_from_slice(&0x80d0_0000_0a0u64.to_le_bytes()); // unaligned low32=0xa0 in pure scratch -> IGNORE
        buf.extend_from_slice(&0x80d0_0000_80cu64.to_le_bytes()); // unaligned (2060, 2061) in pure scratch -> IGNORE
        buf.extend_from_slice(&0x9ff0_0001_fffu64.to_le_bytes()); // TMA bitfield -> IGNORE
        buf.extend_from_slice(&0x9af7_f200_000u64.to_le_bytes()); // real KV base -> relocate
        buf.extend_from_slice(&0x1234_5678u32.to_le_bytes()); // trailing 4 bytes
        let count = map.relocate_slice_excluding_in_place(&mut buf, &[]);
        assert_eq!(count, 5);
        assert_eq!(u64::from_le_bytes(buf[0..8].try_into().unwrap()), 0x7f00_0000_000);
        assert_eq!(u64::from_le_bytes(buf[8..16].try_into().unwrap()), 0x8000_0000_0a0);
        assert_eq!(u64::from_le_bytes(buf[16..24].try_into().unwrap()), 0x8000_0001_000);
        assert_eq!(u64::from_le_bytes(buf[24..32].try_into().unwrap()), 0x8000_000f_fff);
        assert_eq!(u64::from_le_bytes(buf[32..40].try_into().unwrap()), 0x7f00_0010_000);
        assert_eq!(u64::from_le_bytes(buf[40..48].try_into().unwrap()), 0x80c0_0000_000);
        assert_eq!(
            u64::from_le_bytes(buf[48..56].try_into().unwrap()),
            0x7f20_0000_000 + (0x80d0_0000_000 - 0x80c_de00_0000)
        );
        assert_eq!(
            u64::from_le_bytes(buf[56..64].try_into().unwrap()),
            0x7f20_0000_000 + (0x80d0_0008_000 - 0x80c_de00_0000)
        );
        assert_eq!(u64::from_le_bytes(buf[64..72].try_into().unwrap()), 0x80d0_0000_0a0);
        assert_eq!(u64::from_le_bytes(buf[72..80].try_into().unwrap()), 0x80d0_0000_80c);
        assert_eq!(u64::from_le_bytes(buf[80..88].try_into().unwrap()), 0x9ff0_0001_fff);
        assert_eq!(u64::from_le_bytes(buf[88..96].try_into().unwrap()), 0x7f10_0000_000);
        assert_eq!(u32::from_le_bytes(buf[96..100].try_into().unwrap()), 0x1234_5678);

        // Excluded byte ranges (explicitly relocated fields) are left untouched while
        // uncovered inline pointers in the same blob are relocated.
        let mut mixed = Vec::new();
        mixed.extend_from_slice(&0x8000_0000_000u64.to_le_bytes()); // 0..8 excluded
        mixed.extend_from_slice(&0x8000_0010_000u64.to_le_bytes()); // 8..16 relocated
        mixed.extend_from_slice(&0x8000_0020_000u64.to_le_bytes()); // 16..24 excluded
        let mixed_count = map.relocate_slice_excluding_in_place(&mut mixed, &[(0, 8), (16, 24)]);
        assert_eq!(mixed_count, 1);
        assert_eq!(u64::from_le_bytes(mixed[0..8].try_into().unwrap()), 0x8000_0000_000);
        assert_eq!(u64::from_le_bytes(mixed[8..16].try_into().unwrap()), 0x7f00_0010_000);
        assert_eq!(u64::from_le_bytes(mixed[16..24].try_into().unwrap()), 0x8000_0020_000);

        // Short (< 8 byte) slice must never panic or relocate.
        let mut short = [0u8; 7];
        assert_eq!(map.relocate_initial_state_in_place(&mut short), 0);
        // Exact 8-byte slice is processed cleanly; 15-byte slice (limit == 8) stops before partial tail.
        let mut exact8 = 0x8000_0000_000u64.to_le_bytes();
        assert_eq!(map.relocate_initial_state_in_place(&mut exact8), 1);
        assert_eq!(u64::from_le_bytes(exact8), 0x7f00_0000_000);
        let mut slice15 = [0u8; 15];
        slice15[0..8].copy_from_slice(&0x8000_0000_000u64.to_le_bytes());
        assert_eq!(map.relocate_initial_state_in_place(&mut slice15), 1);
        assert_eq!(
            u64::from_le_bytes(slice15[0..8].try_into().unwrap()),
            0x7f00_0000_000
        );
    }

    #[test]
    fn reloc_map_initial_state_preserves_int32_index_tables_and_relocates_real_pointers() {
        let map = RelocMap::from_entries(vec![
            RelocEntry {
                old_start: 0x800_0000_0000,
                old_end: 0x800_4800_0000,
                new_start: 0x7f0_0000_0000,
                pure_scratch: false,
            },
            RelocEntry {
                old_start: 0x80c_de00_0000,
                old_end: 0x80d_d040_0000,
                new_start: 0x7f2_0000_0000,
                pure_scratch: true,
            },
            RelocEntry {
                old_start: 0x897_c0a0_0000,
                old_end: 0x8af_7ea0_0000,
                new_start: 0x7f3_0000_0000,
                pure_scratch: true,
            },
            RelocEntry {
                old_start: 0x8af_7f20_0000,
                old_end: 0x8c7_4220_0000,
                new_start: 0x7f4_0000_0000,
                pure_scratch: true,
            },
            RelocEntry {
                old_start: 0x90c_de00_0000,
                old_end: 0x90d_d040_0000,
                new_start: 0x7f5_0000_0000,
                pure_scratch: true,
            },
            RelocEntry {
                old_start: 0x997_c0a0_0000,
                old_end: 0x9c7_4220_0000,
                new_start: 0x7f6_0000_0000,
                pure_scratch: true,
            },
        ])
        .unwrap();

        // Static `torch.arange(4096, dtype=torch.int32)` index table contains adjacent
        // `(int32, int32)` pairs `(2060, 2061)` (`0x80d_0000_080c`), `(2200, 2201)`..`(2246, 2247)`,
        // `(2316, 2317)`, and `(2456, 2457)`..`(2502, 2503)` whose 64-bit values land inside
        // `pure_scratch` arenas; `relocate_initial_state_in_place` must leave every byte untouched.
        let mut arange = Vec::with_capacity(4096 * 4);
        for i in 0..4096u32 {
            arange.extend_from_slice(&i.to_le_bytes());
        }
        let original_arange = arange.clone();
        assert_eq!(map.relocate_initial_state_in_place(&mut arange), 0);
        assert_eq!(arange, original_arange);

        // Even 256B-aligned small-low32 integer pairs like `(0, 2061)` and `(32768, 2061)` are
        // left untouched in `initial-state`, while exact `old_start` pointers and `lo > 0xffff`
        // pointers are relocated accurately.
        let mut table = Vec::new();
        table.extend_from_slice(&0x800_0000_0000u64.to_le_bytes()); // static exact base -> relocate
        table.extend_from_slice(&0x80c_de00_0000u64.to_le_bytes()); // pure_scratch exact base -> relocate
        table.extend_from_slice(&0x897_c0a0_0000u64.to_le_bytes()); // continuations exact base -> relocate
        table.extend_from_slice(&0x8af_7f20_0000u64.to_le_bytes()); // kv exact base -> relocate
        table.extend_from_slice(&0x80d_0001_0000u64.to_le_bytes()); // pure_scratch lo == 0x10000 -> relocate
        table.extend_from_slice(&0x80d_0000_0000u64.to_le_bytes()); // (0, 2061) -> IGNORE
        table.extend_from_slice(&0x80d_0000_1000u64.to_le_bytes()); // (4096, 2061) -> IGNORE
        table.extend_from_slice(&0x80d_0000_8000u64.to_le_bytes()); // (32768, 2061) -> IGNORE
        table.extend_from_slice(&0x80d_0000_080cu64.to_le_bytes()); // (2060, 2061) -> IGNORE
        assert_eq!(map.relocate_initial_state_in_place(&mut table), 5);
        assert_eq!(u64::from_le_bytes(table[0..8].try_into().unwrap()), 0x7f0_0000_0000);
        assert_eq!(u64::from_le_bytes(table[8..16].try_into().unwrap()), 0x7f2_0000_0000);
        assert_eq!(u64::from_le_bytes(table[16..24].try_into().unwrap()), 0x7f3_0000_0000);
        assert_eq!(u64::from_le_bytes(table[24..32].try_into().unwrap()), 0x7f4_0000_0000);
        assert_eq!(
            u64::from_le_bytes(table[32..40].try_into().unwrap()),
            0x7f2_0000_0000 + (0x80d_0001_0000 - 0x80c_de00_0000)
        );
        assert_eq!(u64::from_le_bytes(table[40..48].try_into().unwrap()), 0x80d_0000_0000);
        assert_eq!(u64::from_le_bytes(table[48..56].try_into().unwrap()), 0x80d_0000_1000);
        assert_eq!(u64::from_le_bytes(table[56..64].try_into().unwrap()), 0x80d_0000_8000);
        assert_eq!(u64::from_le_bytes(table[64..72].try_into().unwrap()), 0x80d_0000_080c);
    }

    #[test]
    fn reloc_map_rejects_overlapping_ranges_and_preserves_128b_tail() {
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
        // bytes 8..128 verbatim (including TMA bitfields and uninitialized stack bytes 64..128).
        let mut tma = vec![0u8; 128];
        tma[0..8].copy_from_slice(&0x8000_0010_000u64.to_le_bytes());
        tma[64..72].copy_from_slice(&0x8000_0020_000u64.to_le_bytes());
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
        assert_eq!(u64::from_le_bytes(tma[0..8].try_into().unwrap()), 0x7f00_0010_000);
        assert_eq!(u64::from_le_bytes(tma[64..72].try_into().unwrap()), 0x8000_0020_000);

        // 2. 128-byte argument whose offset 0 is NOT in the map leaves bytes 8..128 untouched.
        let mut arg128 = vec![0u8; 128];
        arg128[8..16].copy_from_slice(&0x8000_0020_000u64.to_le_bytes());
        let replaced = map
            .relocate_kernel_arg_with(&mut arg128, |_, _| unreachable!(), |_| unreachable!())
            .unwrap();
        assert_eq!(replaced, 0);
        assert_eq!(
            u64::from_le_bytes(arg128[8..16].try_into().unwrap()),
            0x8000_0020_000
        );

        // 3. Raw 128-byte descriptor rejected by cuTensorMapReplaceAddress (`status == 1`)
        // patches only offset 0..8 and preserves bytes 8..128 verbatim.
        let mut raw128 = vec![0u8; 128];
        raw128[0..8].copy_from_slice(&0x8000_0010_000u64.to_le_bytes());
        raw128[64..72].copy_from_slice(&0x8000_0020_000u64.to_le_bytes());
        let replaced = map
            .relocate_kernel_arg_with(&mut raw128, |_, _| 1, |_| unreachable!())
            .unwrap();
        assert_eq!(replaced, 1);
        assert_eq!(
            u64::from_le_bytes(raw128[0..8].try_into().unwrap()),
            0x7f00_0010_000
        );
        assert_eq!(
            u64::from_le_bytes(raw128[64..72].try_into().unwrap()),
            0x8000_0020_000
        );

        // 4. Unexpected CUDA error (`status != 0 && status != 1`) propagates cleanly.
        let mut err128 = vec![0u8; 128];
        err128[0..8].copy_from_slice(&0x8000_0010_000u64.to_le_bytes());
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
