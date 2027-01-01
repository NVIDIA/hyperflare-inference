/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Host-side waits on a memory word for Linux aarch64 cores: CPU feature detection, the generic
//! timer, and `WFET`/`WFE` parks armed on a word's exclusive monitor. Shared by the graph
//! executor's frame-completion wait, the RoCE proxy's idle doorbell wait and the Engram readers'
//! waits for the request flag and the host target's free word.

use std::sync::OnceLock;

const HWCAP_EVTSTRM: libc::c_ulong = 1 << 11;
const HWCAP2_WFXT: libc::c_ulong = 1 << 31;

pub(crate) fn wfxt_available() -> bool {
    static AVAILABLE: OnceLock<bool> = OnceLock::new();
    // SAFETY: getauxval reads the process auxiliary vector and has no preconditions.
    *AVAILABLE.get_or_init(|| unsafe { libc::getauxval(libc::AT_HWCAP2) } & HWCAP2_WFXT != 0)
}

pub(crate) fn evtstrm_available() -> bool {
    static AVAILABLE: OnceLock<bool> = OnceLock::new();
    // SAFETY: getauxval reads the process auxiliary vector and has no preconditions.
    *AVAILABLE.get_or_init(|| unsafe { libc::getauxval(libc::AT_HWCAP) } & HWCAP_EVTSTRM != 0)
}

pub(crate) fn ticks() -> u64 {
    let ticks: u64;
    // SAFETY: CNTVCT_EL0 is readable at EL0 on Linux; the ISB orders the read after earlier loads.
    unsafe { std::arch::asm!("isb", "mrs {t}, cntvct_el0", t = out(reg) ticks, options(nostack)) };
    ticks
}

pub(crate) fn frequency() -> u64 {
    let hz: u64;
    // SAFETY: CNTFRQ_EL0 is readable at EL0 on Linux.
    unsafe { std::arch::asm!("mrs {f}, cntfrq_el0", f = out(reg) hz, options(nomem, nostack)) };
    hz
}

/// Return at once if `word` already differs from `old`; otherwise park until a wake event (such as a
/// store that clears the exclusive monitor on `word`) or until CNTVCT reaches `deadline`. Callers
/// reload the word with the ordering they need.
/// Same sequence as Linux `__cmpwait_case_32`, with WFET bounded by an absolute deadline.
///
/// # Safety
/// `word` must point to a live, 4-byte aligned u32 in coherent memory, and WFxT must be available.
pub(crate) unsafe fn wait_change_wfet(word: *const u32, old: u32, deadline: u64) {
    unsafe {
        std::arch::asm!(
            "sevl",
            "wfe",
            "ldxr {tmp:w}, [{word}]",
            "eor {tmp:w}, {tmp:w}, {old:w}",
            "cbnz {tmp:w}, 2f",
            ".inst 0xd5031009", // wfet x9
            "2:",
            word = in(reg) word,
            old = in(reg) old,
            tmp = out(reg) _,
            in("x9") deadline,
            options(nostack),
        );
    }
}

/// `wait_change_wfet` for a 64-bit word (Linux `__cmpwait_case_64`): the whole word is compared,
/// so a change in either half ends the wait.
///
/// # Safety
/// `word` must point to a live, 8-byte aligned u64 in coherent memory, and WFxT must be available.
pub(crate) unsafe fn wait_change_wfet_u64(word: *const u64, old: u64, deadline: u64) {
    unsafe {
        std::arch::asm!(
            "sevl",
            "wfe",
            "ldxr {tmp}, [{word}]",
            "eor {tmp}, {tmp}, {old}",
            "cbnz {tmp}, 2f",
            ".inst 0xd5031009", // wfet x9
            "2:",
            word = in(reg) word,
            old = in(reg) old,
            tmp = out(reg) _,
            in("x9") deadline,
            options(nostack),
        );
    }
}

/// Park until `word` may differ from `old` or the architectural event stream wakes the core.
///
/// # Safety
/// `word` must point to a live, 4-byte aligned u32 in coherent memory, and EVTSTRM must be
/// available so WFE wakes periodically even if a store does not clear the local monitor.
pub(crate) unsafe fn wait_change_wfe(word: *const u32, old: u32) {
    unsafe {
        std::arch::asm!(
            "sevl",
            "wfe",
            "ldxr {tmp:w}, [{word}]",
            "eor {tmp:w}, {tmp:w}, {old:w}",
            "cbnz {tmp:w}, 2f",
            "wfe",
            "2:",
            word = in(reg) word,
            old = in(reg) old,
            tmp = out(reg) _,
            options(nostack),
        );
    }
}

/// `wait_change_wfe` for a 64-bit word (Linux `__cmpwait_case_64`): the whole word is compared,
/// so a change in either half ends the wait.
///
/// # Safety
/// `word` must point to a live, 8-byte aligned u64 in coherent memory, and EVTSTRM must be
/// available so WFE wakes periodically even if a store does not clear the local monitor.
pub(crate) unsafe fn wait_change_wfe_u64(word: *const u64, old: u64) {
    unsafe {
        std::arch::asm!(
            "sevl",
            "wfe",
            "ldxr {tmp}, [{word}]",
            "eor {tmp}, {tmp}, {old}",
            "cbnz {tmp}, 2f",
            "wfe",
            "2:",
            word = in(reg) word,
            old = in(reg) old,
            tmp = out(reg) _,
            options(nostack),
        );
    }
}

#[cfg(test)]
mod test_support {
    //! Shared affinity, median, and synchronization helpers for CPU-pinned `WFE`/`WFET` tests.
    use std::sync::Mutex;
    use std::time::Instant;

    pub(super) static PINNED_WAIT_TEST_LOCK: Mutex<()> = Mutex::new(());

    pub(super) fn median(mut v: Vec<u64>) -> Option<u64> {
        v.sort_unstable();
        (!v.is_empty()).then(|| v[(v.len() - 1) / 2])
    }

    pub(super) fn pin_to(cpus: &[usize]) -> bool {
        // SAFETY: a zeroed cpu_set_t with valid CPU indices is a valid affinity mask.
        unsafe {
            let mut set: libc::cpu_set_t = std::mem::zeroed();
            for &c in cpus {
                libc::CPU_SET(c, &mut set);
            }
            libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set) == 0
        }
    }

    pub(super) fn allowed_cpus() -> Vec<usize> {
        // SAFETY: a zeroed cpu_set_t is valid; sched_getaffinity fills it.
        unsafe {
            let mut set: libc::cpu_set_t = std::mem::zeroed();
            assert_eq!(
                libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut set),
                0
            );
            (0..libc::CPU_SETSIZE as usize)
                .filter(|&c| libc::CPU_ISSET(c, &set))
                .collect()
        }
    }

    /// Restores the test thread's affinity, including when a test panics.
    pub(super) struct RestoreAffinity(pub(super) Vec<usize>);

    impl Drop for RestoreAffinity {
        fn drop(&mut self) {
            if !pin_to(&self.0) {
                eprintln!("could not restore the test thread's CPU affinity");
            }
        }
    }

    pub(super) fn await_until(mut ready: impl FnMut() -> bool, deadline: Instant) -> bool {
        while !ready() {
            if Instant::now() > deadline {
                return false;
            }
            std::hint::spin_loop();
        }
        true
    }
}

#[cfg(test)]
mod wfe_wait {
    //! Direct CPU tests for `wait_change_wfe` and `wait_change_wfe_u64` on Linux aarch64 cores
    //! with `EVTSTRM`, against a bare `clrex; sevl; wfe; wfe` reference that no store can wake.
    //! Bounds are on medians so occasional preemption cannot flake them, and timing assertions skip
    //! cleanly with a message if background wakes occur faster than 20 us.
    use super::test_support::{
        PINNED_WAIT_TEST_LOCK, RestoreAffinity, allowed_cpus, await_until, median, pin_to,
    };
    use super::{evtstrm_available, frequency, ticks, wait_change_wfe, wait_change_wfe_u64};
    use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

    #[repr(C, align(4096))]
    struct Page<T>(T);

    static PARK_WORD_32: Page<AtomicU32> = Page(AtomicU32::new(5));
    static TRIAL_WORD_32: Page<AtomicU32> = Page(AtomicU32::new(u32::MAX));
    static CONTROL_WORD_32: Page<AtomicU32> = Page(AtomicU32::new(u32::MAX));
    static STORED_AT_32: Page<AtomicU64> = Page(AtomicU64::new(0));
    static PARK_WORD_64: Page<AtomicU64> = Page(AtomicU64::new((5u64 << 32) | 5));
    static TRIAL_WORD_64: Page<AtomicU64> = Page(AtomicU64::new(u64::MAX));
    static CONTROL_WORD_64: Page<AtomicU64> = Page(AtomicU64::new(u64::MAX));
    static STORED_AT_64: Page<AtomicU64> = Page(AtomicU64::new(0));

    /// Bare WFE with no monitor armed: only architectural events (such as EVTSTRM) end it.
    fn reference_wfe() {
        // SAFETY: clrex/sevl/wfe have no memory operands; EVTSTRM is checked by the caller.
        unsafe {
            std::arch::asm!("clrex", "sevl", "wfe", "wfe", options(nostack));
        }
    }

    /// Measure `pairs` interleaved two-park samples of `park` and `reference_wfe`, returning the
    /// per-park median in counter ticks for each arm.
    ///
    /// Pairing two consecutive parks per sample sums both halves of a dual physical+virtual
    /// generic-timer event stream on virtualized Linux guests (where `CNTHCTL_EL2` and
    /// `CNTKCTL_EL1` fire at the same period with a constant `CNTVOFF_EL2` phase offset), so
    /// alternating arms cannot phase-lock onto unequal inter-edge gaps.
    fn median_paired_wfe_parks(mut park: impl FnMut(), pairs: usize) -> (u64, u64) {
        let (mut target, mut reference) = (Vec::with_capacity(pairs), Vec::with_capacity(pairs));
        for i in 0..2 * pairs {
            let start = ticks();
            if i % 2 == 0 {
                park();
                park();
                target.push(ticks() - start);
            } else {
                reference_wfe();
                reference_wfe();
                reference.push(ticks() - start);
            }
        }
        (median(target).unwrap() / 2, median(reference).unwrap() / 2)
    }

    #[test]
    fn wait_change_wfe_returns_parks_and_wakes_on_store() {
        let _guard = PINNED_WAIT_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if !evtstrm_available() || frequency() < 1_000_000 {
            eprintln!("skipped: needs EVTSTRM and a counter of at least 1 MHz");
            return;
        }
        let f = frequency();
        let us = |t: u64| t as f64 * 1e6 / f as f64;
        let cpus = allowed_cpus();
        let _restore = RestoreAffinity(cpus.clone());
        // Pin to the last allowed CPUs so these tests stay disjoint from `wfet_wait` (`cpus[0..2]`)
        // on hosts with 4+ CPUs.
        let reader_cpu = if cpus.len() >= 2 {
            cpus[cpus.len() - 2]
        } else {
            cpus[0]
        };
        assert!(pin_to(&[reader_cpu]), "could not pin the test thread");

        // Differing value returns immediately without parking (5000 calls << 50 ms).
        let best = (0..3)
            .map(|_| {
                let start = ticks();
                for _ in 0..5000 {
                    // SAFETY: PARK_WORD_32 is live, 4-byte aligned, and EVTSTRM is available.
                    unsafe { wait_change_wfe(PARK_WORD_32.0.as_ptr(), 4) };
                }
                ticks() - start
            })
            .min()
            .unwrap();
        assert!(
            best < f / 20,
            "changed u32 value parked: {:.0} us for 5000 calls",
            us(best)
        );

        // Interleaved two-park samples against bare WFE reference so both arms see the same
        // combined event-stream period.
        let (parked, reference) = median_paired_wfe_parks(
            || {
                // SAFETY: PARK_WORD_32 is live, 4-byte aligned, and EVTSTRM is available.
                unsafe { wait_change_wfe(PARK_WORD_32.0.as_ptr(), 5) };
            },
            100,
        );
        eprintln!(
            "u32 WFE park: median {:.1} us, reference {:.1} us",
            us(parked),
            us(reference)
        );
        let conclusive = reference >= f / 50_000;
        if conclusive {
            assert!(
                2 * parked >= reference,
                "u32 wait_change_wfe did not park: {:.1} us vs {:.1} us",
                us(parked),
                us(reference)
            );
        } else {
            eprintln!(
                "u32 park timing check inconclusive: background wakes every {:.1} us",
                us(reference)
            );
        }

        if cpus.len() < 2 {
            eprintln!("u32 store trials skipped: fewer than two CPUs");
            return;
        }
        const TRIALS: u32 = 50;
        let writer_cpu = cpus[cpus.len() - 1];
        let (ready_tx, ready_rx) = std::sync::mpsc::channel();
        let writer = std::thread::spawn(move || {
            let pinned = pin_to(&[writer_cpu]);
            ready_tx.send(pinned).unwrap();
            if !pinned {
                return;
            }
            for i in 0..2 * TRIALS {
                let word = if i % 2 == 1 {
                    &CONTROL_WORD_32.0
                } else {
                    &TRIAL_WORD_32.0
                };
                let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
                if !await_until(|| word.load(Ordering::Acquire) == 2 * i, deadline) {
                    return;
                }
                std::thread::sleep(std::time::Duration::from_micros(
                    200 + (i as u64 * 97) % 500,
                ));
                STORED_AT_32.0.store(ticks(), Ordering::Relaxed);
                word.store(2 * i + 1, Ordering::Release);
            }
        });
        assert!(ready_rx.recv().unwrap(), "could not pin the writer thread");
        let (mut woken, mut control) = (Vec::new(), Vec::new());
        for i in 0..2 * TRIALS {
            let word = if i % 2 == 1 {
                &CONTROL_WORD_32.0
            } else {
                &TRIAL_WORD_32.0
            };
            word.store(2 * i, Ordering::Release);
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
            while word.load(Ordering::Acquire) == 2 * i {
                assert!(
                    std::time::Instant::now() < deadline,
                    "u32 store trial {i} timed out"
                );
                if i % 2 == 1 {
                    reference_wfe();
                } else {
                    // SAFETY: word is live, 4-byte aligned, and EVTSTRM is available.
                    unsafe { wait_change_wfe(word.as_ptr(), 2 * i) };
                }
            }
            let (now, at) = (ticks(), STORED_AT_32.0.load(Ordering::Acquire));
            if now >= at {
                if i % 2 == 1 {
                    control.push(now - at);
                } else {
                    woken.push(now - at);
                }
            }
        }
        writer.join().unwrap();
        assert!(woken.len() >= 45 && control.len() >= 45);
        let (w, c) = (median(woken).unwrap(), median(control).unwrap());
        eprintln!(
            "u32 store seen after: median {:.1} us; control {:.1} us",
            us(w),
            us(c)
        );
        if conclusive && c >= f / 50_000 {
            assert!(
                4 * w <= c,
                "u32 store did not wake WFE park: {:.1} vs {:.1} us",
                us(w),
                us(c)
            );
        } else {
            eprintln!(
                "u32 store-wake check inconclusive: background wakes take {:.1} us",
                us(c)
            );
        }
    }

    #[test]
    fn wait_change_wfe_u64_compares_the_whole_word_parks_and_wakes_on_upper_half_store() {
        let _guard = PINNED_WAIT_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if !evtstrm_available() || frequency() < 1_000_000 {
            eprintln!("skipped: needs EVTSTRM and a counter of at least 1 MHz");
            return;
        }
        let f = frequency();
        let us = |t: u64| t as f64 * 1e6 / f as f64;
        let cpus = allowed_cpus();
        let _restore = RestoreAffinity(cpus.clone());
        let reader_cpu = if cpus.len() >= 2 {
            cpus[cpus.len() - 2]
        } else {
            cpus[0]
        };
        assert!(pin_to(&[reader_cpu]), "could not pin the test thread");
        let word = PARK_WORD_64.0.as_ptr();
        let held = PARK_WORD_64.0.load(Ordering::Relaxed);

        // Values differing only in the high half, only in the low half, or in both return at once.
        for old in [held ^ (1 << 40), held ^ 1, !held] {
            let best = (0..3)
                .map(|_| {
                    let start = ticks();
                    for _ in 0..5000 {
                        // SAFETY: word is live, 8-byte aligned, and EVTSTRM is available.
                        unsafe { wait_change_wfe_u64(word, old) };
                    }
                    ticks() - start
                })
                .min()
                .unwrap();
            assert!(
                best < f / 20,
                "{old:#x} parked: {:.0} us for 5000 calls",
                us(best)
            );
        }

        // Unchanged 64-bit word parks as long as the bare WFE reference.
        let (wide, reference) = median_paired_wfe_parks(
            || {
                // SAFETY: word is live, 8-byte aligned, and EVTSTRM is available.
                unsafe { wait_change_wfe_u64(word, held) };
            },
            100,
        );
        eprintln!(
            "u64 WFE park: median {:.1} us, reference {:.1} us",
            us(wide),
            us(reference)
        );
        let conclusive = reference >= f / 50_000;
        if conclusive {
            assert!(
                2 * wide >= reference,
                "u64 wait_change_wfe_u64 did not park: {:.1} us vs {:.1} us",
                us(wide),
                us(reference)
            );
        } else {
            eprintln!(
                "u64 park timing check inconclusive: background wakes every {:.1} us",
                us(reference)
            );
        }

        if cpus.len() < 2 {
            eprintln!("u64 store trials skipped: fewer than two CPUs");
            return;
        }
        // Cross-CPU store modifying only the upper 32 bits wakes wait_change_wfe_u64 promptly.
        const TRIALS: u32 = 50;
        let writer_cpu = cpus[cpus.len() - 1];
        let (ready_tx, ready_rx) = std::sync::mpsc::channel();
        let writer = std::thread::spawn(move || {
            let pinned = pin_to(&[writer_cpu]);
            ready_tx.send(pinned).unwrap();
            if !pinned {
                return;
            }
            for i in 0..2 * TRIALS {
                let target = if i % 2 == 1 {
                    &CONTROL_WORD_64.0
                } else {
                    &TRIAL_WORD_64.0
                };
                let start_val = (2 * i as u64) << 32 | 0x55aa;
                let next_val = ((2 * i as u64) + 1) << 32 | 0x55aa;
                let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
                if !await_until(|| target.load(Ordering::Acquire) == start_val, deadline) {
                    return;
                }
                std::thread::sleep(std::time::Duration::from_micros(
                    200 + (i as u64 * 97) % 500,
                ));
                STORED_AT_64.0.store(ticks(), Ordering::Relaxed);
                target.store(next_val, Ordering::Release);
            }
        });
        assert!(ready_rx.recv().unwrap(), "could not pin the writer thread");
        let (mut woken, mut control) = (Vec::new(), Vec::new());
        for i in 0..2 * TRIALS {
            let target = if i % 2 == 1 {
                &CONTROL_WORD_64.0
            } else {
                &TRIAL_WORD_64.0
            };
            let start_val = (2 * i as u64) << 32 | 0x55aa;
            target.store(start_val, Ordering::Release);
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
            while target.load(Ordering::Acquire) == start_val {
                assert!(
                    std::time::Instant::now() < deadline,
                    "u64 store trial {i} timed out"
                );
                if i % 2 == 1 {
                    reference_wfe();
                } else {
                    // SAFETY: target is live, 8-byte aligned, and EVTSTRM is available.
                    unsafe { wait_change_wfe_u64(target.as_ptr(), start_val) };
                }
            }
            let (now, at) = (ticks(), STORED_AT_64.0.load(Ordering::Acquire));
            if now >= at {
                if i % 2 == 1 {
                    control.push(now - at);
                } else {
                    woken.push(now - at);
                }
            }
        }
        writer.join().unwrap();
        assert!(woken.len() >= 45 && control.len() >= 45);
        let (w, c) = (median(woken).unwrap(), median(control).unwrap());
        eprintln!(
            "u64 upper-half store seen after: median {:.1} us; control {:.1} us",
            us(w),
            us(c)
        );
        if conclusive && c >= f / 50_000 {
            assert!(
                4 * w <= c,
                "u64 store did not wake WFE park: {:.1} vs {:.1} us",
                us(w),
                us(c)
            );
        } else {
            eprintln!(
                "u64 store-wake check inconclusive: background wakes take {:.1} us",
                us(c)
            );
        }
    }
}

#[cfg(all(test, feature = "runtime-core"))]
mod gpu_store_tests {
    //! A GPU store to a mapped host word must end a `WFET` or `WFE` park in progress, as the graph
    //! executor's frame wait, the RoCE proxy's doorbell wait and the Engram readers' waits rely on
    //! (`WFET` checked on GB10; `WFE` checked on Jetson Orin).
    //!
    //! The test thread parks repeatedly, as the proxy does, in an instrumented copy of the
    //! sequence of `wait_change_wfet` / `wait_change_wfe` (32-bit parks) or
    //! `wait_change_wfet_u64` / `wait_change_wfe_u64` (64-bit parks). It reports whether the
    //! compare exited early; otherwise it reads the counter right before `WFET`/`WFE`, loads the
    //! watched word right after it, then reads the counter again (`ISB` before each counter read,
    //! no stores between `LDXR` and `WFET`/`WFE`). A CUDA stream waits on a gate word, then writes
    //! the next value to the target word: the low 32 bits for 32-bit parks
    //! (`cuStreamWriteValue32`), the whole 64-bit word for 64-bit parks (`cuStreamWriteValue64`).
    //! The Engram request flag is published by an 8-byte store from a kernel, which this test does
    //! not reproduce. A thread pinned to another CPU opens the gate after a 500 us guard delay and
    //! reads the counter right before and right after its store. Target trials park on the target
    //! word; control trials park the same way on a word nobody writes while the GPU writes the
    //! target. Parks are classified after the trial: a target park counts as a candidate wake if it
    //! began before the gate opened, returned after the gate store and before its deadline, and
    //! loaded the new value right after `WFET`/`WFE`; a control park is recorded if it spans the
    //! gate the same way.
    use super::test_support::{
        PINNED_WAIT_TEST_LOCK, RestoreAffinity, allowed_cpus, median, pin_to,
    };
    use super::{evtstrm_available, frequency, ticks, wfxt_available};
    use crate::cuda::{PinnedHost, Stream};
    use crate::runtime_core::driver::Driver;
    use std::cell::Cell;
    use std::mem::ManuallyDrop;
    use std::sync::Barrier;
    use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
    use std::time::{Duration, Instant};

    /// One pass of the instrumented wait sequence.
    #[derive(Clone, Copy)]
    enum Park {
        /// The compare saw a changed value; no park.
        CompareExit,
        /// Counter right before `WFET`/`WFE`, the word loaded right after it, counter after that load.
        Parked { before: u64, seen: u64, after: u64 },
    }

    /// `wait_change_wfet` / `wait_change_wfe` sequence on the low 32 bits at `word`, or, with
    /// `wide`, `wait_change_wfet_u64` / `wait_change_wfe_u64` on the 64-bit word, instrumented.
    /// `deadline = Some(t)` uses `WFET`; `deadline = None` uses `WFE`.
    fn instrumented_park(word: &AtomicU64, wide: bool, old: u64, deadline: Option<u64>) -> Park {
        macro_rules! park_asm {
            ($old_expr:expr, $seen_ty:ty, $s:literal, $wait_insn:literal $(, $dl:expr)?) => {{
                let (parked, before, seen, after): (u64, u64, $seen_ty, u64);
                std::arch::asm!(
                    "mov {parked}, #0",
                    "mov {before}, #0",
                    concat!("mov {seen", $s, "}, #0"),
                    "mov {after}, #0",
                    "sevl",
                    "wfe",
                    concat!("ldxr {tmp", $s, "}, [{word}]"),
                    concat!("eor {tmp", $s, "}, {tmp", $s, "}, {old", $s, "}"),
                    concat!("cbnz {tmp", $s, "}, 2f"),
                    "isb",
                    "mrs {before}, cntvct_el0",
                    $wait_insn,
                    concat!("ldr {seen", $s, "}, [{word}]"),
                    "isb",
                    "mrs {after}, cntvct_el0",
                    "mov {parked}, #1",
                    "2:",
                    word = in(reg) word.as_ptr(),
                    old = in(reg) $old_expr,
                    tmp = out(reg) _,
                    parked = out(reg) parked,
                    before = out(reg) before,
                    seen = out(reg) seen,
                    after = out(reg) after,
                    $(in("x9") $dl,)?
                    options(nostack),
                );
                (parked, before, seen as u64, after)
            }};
        }

        // SAFETY: `word` is live, 8-byte aligned, coherent mapped host memory; WFxT / EVTSTRM is
        // checked by the caller.
        let (parked, before, seen, after) = unsafe {
            match (wide, deadline) {
                (true, Some(dl)) => park_asm!(old, u64, "", ".inst 0xd5031009", dl),
                (false, Some(dl)) => park_asm!(old as u32, u32, ":w", ".inst 0xd5031009", dl),
                (true, None) => park_asm!(old, u64, "", "wfe"),
                (false, None) => park_asm!(old as u32, u32, ":w", "wfe"),
            }
        };
        if parked == 1 {
            Park::Parked {
                before,
                seen,
                after,
            }
        } else {
            Park::CompareExit
        }
    }

    /// Host-side view of the first 32-bit word of a mapped buffer; `Stream::mapped_host_buffer`
    /// zeroes it.
    fn word(host: &PinnedHost) -> &AtomicU32 {
        // SAFETY: the buffer is page-aligned, at least 4 KiB, and outlives the reference.
        unsafe { &*(host.address() as *const AtomicU32) }
    }

    /// Host-side view of the first 64-bit word of a mapped buffer.
    fn word64(host: &PinnedHost) -> &AtomicU64 {
        // SAFETY: the buffer is page-aligned, at least 4 KiB, and outlives the reference.
        unsafe { &*(host.address() as *const AtomicU64) }
    }

    /// The mapped gate, target and untouched words. On drop, also when the test panics, opens the
    /// gate of the last enqueued trial so the stream cannot wait on it forever, drains the stream,
    /// and frees the buffers only if the drain succeeded.
    struct Mapped<'a> {
        stream: &'a Stream,
        buffers: ManuallyDrop<[PinnedHost; 3]>,
        last: Cell<u32>,
    }

    impl Drop for Mapped<'_> {
        fn drop(&mut self) {
            word(&self.buffers[0]).store(self.last.get(), Ordering::Release);
            match self.stream.synchronize() {
                // SAFETY: the stream is drained and nothing uses the buffers after this.
                Ok(()) => unsafe { ManuallyDrop::drop(&mut self.buffers) },
                Err(error) => {
                    eprintln!("stream drain failed, the mapped buffers stay allocated: {error}");
                    if !std::thread::panicking() {
                        panic!("stream drain failed: {error}");
                    }
                }
            }
        }
    }

    /// Outcomes of one width's trials.
    #[derive(Default)]
    struct Tally {
        woken: Vec<u64>,
        control: Vec<u64>,
        before_first: u32,
        between: u32,
        at_deadline: u32,
        unclassified: u32,
    }

    #[test]
    #[ignore = "requires CUDA device 0 on an aarch64 core with FEAT_WFxT"]
    fn gpu_store_to_mapped_host_word_ends_a_wfet_park() {
        if !wfxt_available() || frequency() < 1_000_000 {
            eprintln!("skipped: needs FEAT_WFxT and a counter of at least 1 MHz");
            return;
        }
        run_gpu_store_park_test(true);
    }

    #[test]
    #[ignore = "requires CUDA device 0 on an aarch64 core with EVTSTRM"]
    fn gpu_store_to_mapped_host_word_ends_a_wfe_park() {
        if !evtstrm_available() || frequency() < 1_000_000 {
            eprintln!("skipped: needs EVTSTRM and a counter of at least 1 MHz");
            return;
        }
        run_gpu_store_park_test(false);
    }

    fn run_gpu_store_park_test(use_wfet: bool) {
        let _guard = PINNED_WAIT_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let cpus = allowed_cpus();
        if cpus.len() < 2 {
            eprintln!("skipped: needs two CPUs");
            return;
        }
        // The parking thread and the gate opener run on different CPUs: a parked thread does not
        // yield, so an opener sharing its CPU would wait for preemption.
        let _restore = RestoreAffinity(cpus.clone());
        assert!(pin_to(&cpus[..1]), "could not pin the parking thread");
        let driver = Driver::load().unwrap();
        let Some(write64) = driver.stream_write_value64 else {
            eprintln!("skipped: the 64-bit trials need cuStreamWriteValue64_v2");
            return;
        };
        let mut context = std::ptr::null_mut();
        // SAFETY: Driver signatures match cuda.h and the output pointers are valid.
        unsafe {
            driver.check("cuInit", (driver.init)(0)).unwrap();
            let mut device = 0;
            driver
                .check("cuDeviceGet", (driver.device)(&mut device, 0))
                .unwrap();
            driver
                .check(
                    "cuCtxCreate_v2",
                    (driver.context_create)(&mut context, 0, device),
                )
                .unwrap();
        }
        let f = frequency();
        let us = |t: u64| t as f64 * 1e6 / f as f64;
        let slice = f / 1000; // the proxy's 1 ms park deadline
        let mut tallies = [Tally::default(), Tally::default()];
        const TRIALS: u32 = 60;
        {
            let stream = Stream::open(context as usize, 0).unwrap();
            // Separate 4 KiB allocations: the gate, the target and the untouched word never share
            // an exclusive reservation granule.
            let mapped = Mapped {
                stream: &stream,
                buffers: ManuallyDrop::new(
                    [(); 3].map(|()| stream.mapped_host_buffer(4096).unwrap()),
                ),
                last: Cell::new(0),
            };
            let [gate, target, untouched] = &*mapped.buffers;
            let gate_device = stream.mapped_address(gate).unwrap();
            let target_device = stream.mapped_address(target).unwrap();
            let mut gate_value = 0u32;
            for (wide, tally) in [false, true].into_iter().zip(tallies.iter_mut()) {
                for i in 1..=TRIALS {
                    let control_trial = i % 2 == 0;
                    gate_value += 1;
                    let old = word(target).load(Ordering::Acquire);
                    let old_target = word64(target).load(Ordering::Acquire);
                    mapped.last.set(gate_value);
                    // SAFETY: the mapped words stay allocated until `mapped` drains the stream;
                    // `write64` matches cuStreamWriteValue64_v2 and `stream` is live.
                    unsafe {
                        stream.wait_value(gate_device, gate_value).unwrap();
                        if wide {
                            driver
                                .check(
                                    "cuStreamWriteValue64_v2",
                                    write64(
                                        stream.raw_handle() as _,
                                        target_device as u64,
                                        old_target.wrapping_add(1),
                                        0,
                                    ),
                                )
                                .unwrap();
                        } else {
                            stream
                                .write_value(target_device, old.wrapping_add(1))
                                .unwrap();
                        }
                    }
                    let (watched, watched_old) = if control_trial {
                        (word64(untouched), 0)
                    } else {
                        (word64(target), old_target)
                    };
                    let (gate_lo, gate_hi) = (AtomicU64::new(0), AtomicU64::new(0));
                    let opener_pinned = AtomicBool::new(false);
                    let ready = Barrier::new(2);
                    let mut parks: Vec<(Park, Option<u64>)> = Vec::new();
                    // Scoped: the opener always opens the gate and is joined, even if this thread
                    // panics.
                    std::thread::scope(|scope| {
                        scope.spawn(|| {
                            opener_pinned.store(pin_to(&cpus[1..2]), Ordering::Relaxed);
                            ready.wait();
                            std::thread::sleep(Duration::from_micros(500));
                            gate_lo.store(ticks(), Ordering::Relaxed);
                            word(gate).store(gate_value, Ordering::Release);
                            // SAFETY: DSB has no operands; `hi` is read after the gate store
                            // completes.
                            unsafe { std::arch::asm!("dsb sy", options(nostack, preserves_flags)) };
                            gate_hi.store(ticks(), Ordering::Release);
                        });
                        ready.wait();
                        let give_up = Instant::now() + Duration::from_secs(5);
                        loop {
                            assert!(
                                Instant::now() < give_up,
                                "trial {gate_value} did not finish"
                            );
                            let deadline = use_wfet.then(|| ticks() + slice);
                            let park = instrumented_park(watched, wide, watched_old, deadline);
                            parks.push((park, deadline));
                            if word(target).load(Ordering::Acquire) != old {
                                break;
                            }
                        }
                    });
                    assert!(
                        opener_pinned.load(Ordering::Relaxed),
                        "could not pin the gate opener"
                    );
                    let (lo, hi) = (
                        gate_lo.load(Ordering::Acquire),
                        gate_hi.load(Ordering::Acquire),
                    );
                    let spans = |before: u64, after: u64| before < lo && after > hi;
                    if control_trial {
                        if let Some(after) = parks.iter().find_map(|&(park, _)| match park {
                            Park::Parked { before, after, .. } if spans(before, after) => {
                                Some(after)
                            }
                            _ => None,
                        }) {
                            tally.control.push(after - hi);
                        }
                        continue;
                    }
                    match parks.last().copied() {
                        Some((Park::CompareExit, _)) if parks.len() == 1 => tally.before_first += 1,
                        Some((Park::CompareExit, _)) => tally.between += 1,
                        Some((
                            Park::Parked {
                                before,
                                seen,
                                after,
                            },
                            deadline,
                        )) => {
                            let seen_old = if wide { old_target } else { old as u64 };
                            if deadline.is_some_and(|dl| after >= dl) {
                                tally.at_deadline += 1;
                            } else if spans(before, after) && seen != seen_old {
                                tally.woken.push(after - hi);
                            } else {
                                tally.unclassified += 1;
                            }
                        }
                        None => unreachable!("every trial parks at least once"),
                    }
                }
            }
        }
        // SAFETY: every stream and buffer on this context was dropped above.
        unsafe {
            driver
                .check("cuCtxDestroy_v2", (driver.context_destroy)(context))
                .unwrap();
        }
        let n = TRIALS / 2;
        for (bits, tally) in [32, 64].into_iter().zip(tallies) {
            eprintln!(
                "{bits}-bit target parks: {} of {n} candidate wakes (gate store -> return median \
                 {:.1} us), {} stores before the first park, {} between parks, {} at the \
                 deadline, {} unclassified; control parks spanning the gate: {} of {n}, returned \
                 after a median of {:.1} us",
                tally.woken.len(),
                median(tally.woken.clone()).map_or(f64::NAN, us),
                tally.before_first,
                tally.between,
                tally.at_deadline,
                tally.unclassified,
                tally.control.len(),
                median(tally.control.clone()).map_or(f64::NAN, us),
            );
            assert_eq!(
                tally.before_first, 0,
                "{bits}-bit: the guard delay did not keep the store after the first park"
            );
            if use_wfet {
                assert_eq!(
                    tally.at_deadline, 0,
                    "{bits}-bit: a park saw the store only at its deadline"
                );
            }
            // A park spanning the gate can end on a background event before the store is
            // visible; the store is then seen by the loop's next load or ends a park that began
            // after the gate opened. Such trials are unclassified.
            assert!(
                tally.woken.len() as u32 * 3 >= n * 2,
                "{bits}-bit: too few parks ended on the GPU store"
            );
            assert!(
                tally.control.len() as u32 * 2 >= n,
                "{bits}-bit: too few control parks spanned the gate"
            );
            let (w, c) = (median(tally.woken).unwrap(), median(tally.control).unwrap());
            if c >= f / 20_000 {
                // Control parks end on the next background event (about half its period on
                // average) or their deadline; parks on the target follow the GPU store within
                // the stream's reaction time.
                assert!(
                    4 * w <= c,
                    "{bits}-bit: parks on the target did not end sooner than unrelated parks"
                );
            } else {
                eprintln!(
                    "{bits}-bit inconclusive: unrelated parks end after {:.1} us anyway",
                    us(c)
                );
            }
        }
    }
}
