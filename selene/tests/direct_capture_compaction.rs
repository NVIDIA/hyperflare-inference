// SPDX-License-Identifier: Apache-2.0

use flare_selene::{
    codec_copy::CaptureWindow,
    shared::{
        packed::crc32,
        wire::{
            PackedUnit,
            packed_unit::{Kind, Representation},
        },
    },
};
use std::{
    alloc::{GlobalAlloc, Layout, System},
    cell::Cell,
    sync::atomic::{AtomicUsize, Ordering::Relaxed},
};

struct CountingAlloc;

#[global_allocator]
static ALLOCATOR: CountingAlloc = CountingAlloc;

thread_local! {
    static TRACKING: Cell<bool> = const { Cell::new(false) };
}
static ALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);
static ALLOC_BYTES: AtomicUsize = AtomicUsize::new(0);
static MAX_ALLOC: AtomicUsize = AtomicUsize::new(0);

fn record(bytes: usize) {
    if TRACKING.try_with(Cell::get).unwrap_or(false) {
        ALLOC_CALLS.fetch_add(1, Relaxed);
        ALLOC_BYTES.fetch_add(bytes, Relaxed);
        MAX_ALLOC.fetch_max(bytes, Relaxed);
    }
}

// SAFETY: counting uses only constant-initialized thread-local storage and atomics.
// Each operation forwards the caller's pointers, layouts and sizes unchanged.
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record(layout.size());
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record(layout.size());
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        record(size);
        unsafe { System.realloc(ptr, layout, size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[test]
fn direct_capture_bounds_finalization_allocations() {
    const PAGES: usize = 64;
    const RANKS: usize = 4;
    const PACKET: usize = 16 * 1024 + 17;
    const SLAB: usize = 64 * 1024;

    let mut payload = vec![0u8; PAGES * RANKS * PACKET];
    for (id, packet) in payload.chunks_exact_mut(PACKET).enumerate() {
        for (i, byte) in packet.iter_mut().enumerate() {
            *byte = (id ^ (i * 17) ^ (i >> 8)) as u8;
        }
    }
    for copies in [1, 2, 4] {
        let mut slabs = vec![0u8; payload.len().next_multiple_of(SLAB)];
        let addrs = slabs
            .chunks_exact_mut(SLAB)
            .map(|s| s.as_mut_ptr() as usize)
            .collect();
        let capture = CaptureWindow::with_slabs(addrs, vec![], SLAB);
        let expected = &payload[..payload.len() / copies];
        let groups = RANKS / copies;
        // Reserve high ranks first so physical order differs from directory order.
        for (i, packet) in expected.chunks_exact(PACKET).enumerate() {
            let owner = (groups - 1 - i % groups) * copies;
            let stored_crc = crc32(packet);
            for rank in (owner..owner + copies).rev() {
                let unit = PackedUnit {
                    kind: Kind::Page as i32,
                    logical_index: (i / groups) as u64,
                    stored_rank: rank as u32,
                    representation: Representation::Packet as i32,
                    profile: vec![7; 32],
                    stored_length: PACKET as u64,
                    original_length: 32 * 1024,
                    stored_crc,
                    ..Default::default()
                };
                capture.push_slice(unit, packet);
            }
        }

        TRACKING.set(true);
        let result = capture.take_direct();
        TRACKING.set(false);
        let calls = ALLOC_CALLS.swap(0, Relaxed);
        let bytes = ALLOC_BYTES.swap(0, Relaxed);
        let max = MAX_ALLOC.swap(0, Relaxed);
        if copies == 1 {
            assert_eq!((calls, bytes), (0, 0));
        } else {
            assert!(
                calls >= PAGES * groups,
                "copies={copies} alloc_calls={calls}"
            );
            assert!(max <= 1024, "copies={copies} max_alloc={max}");
            assert!(bytes <= 64 * 1024, "copies={copies} alloc_bytes={bytes}");
        }

        let (dir, keep, _, _) = result.unwrap().unwrap();
        assert_eq!(keep, expected.len().div_ceil(SLAB));
        assert_eq!(dir.len(), PAGES * groups);
        assert!(&slabs[..expected.len()] == expected, "copies={copies}");
        for (i, (unit, offset)) in dir
            .chunks_exact(groups)
            .flat_map(|p| p.iter().rev())
            .enumerate()
        {
            assert_eq!(unit.logical_index, (i / groups) as u64);
            assert_eq!(*offset, i * PACKET);
        }
    }
}
