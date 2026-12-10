/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Automatic static ELF64 cubin stack-limit sizing for CUDA contexts.
//!
//! An exported core records the exporting context's driver limits (`cuCtxGetLimit`), and a load
//! replays them with `cuCtxSetLimit`. The recorded `CU_LIMIT_STACK_SIZE` is typically the
//! driver's default of 1,024 bytes per thread. Because the CUDA driver backs the per-thread
//! stack across every thread the GPU can hold resident concurrently, a limit far above what any
//! registered kernel uses reserves hundreds of MiB of device memory that the KV cache could use.
//!
//! Before applying `CU_LIMIT_STACK_SIZE`, this module inspects the ELF64 cubins of every module
//! referenced by the core's registered functions plus any embedded GPU codec cubin (`kv_codec_gpu`)
//! when GPU checkpoint compression is enabled (because CUDA Green Contexts share
//! `CU_LIMIT_STACK_SIZE` with the primary context and sibling Green Contexts). For each cubin it parses:
//! - `.nv.info` per-symbol `EIATTR_FRAME_SIZE` (`0x11`), `EIATTR_MIN_STACK_SIZE` (`0x12`), and
//!   `EIATTR_MAX_STACK_SIZE` (`0x23`) records (verified against CUDA 13.2 `cuobjdump --dump-elf`),
//! - per-function `.nv.info.<fn>` `EIATTR_CRS_STACK_SIZE` (`0x1e`) unbounded sentinels and
//!   `EIATTR_EXTERNS` (`0x0f`) unresolved external calls,
//! - `.nv.local.<sym>` NOBITS section sizes,
//! - `SHT_CUDA_CALLGRAPH` subsections (verifying alignment, rejecting non-empty indirect/prototype
//!   subsections, detecting cycles, and bounding direct-call DAG paths), and
//! - `SHT_CUDA_PROTOTYPE` sections (failing closed when indirect-call prototypes are present).
//!
//! Frame-only records (`EIATTR_FRAME_SIZE` without `EIATTR_MIN_STACK_SIZE` or
//! `EIATTR_MAX_STACK_SIZE`) are treated as unbounded because a function's own frame excludes
//! callees. When every registered kernel (and GPU codec kernel, if active) has a statically
//! bounded, non-recursive call-tree stack requirement, `CU_LIMIT_STACK_SIZE` is lowered uniformly
//! across the primary context and all Green Contexts to:
//!
//! ```text
//! target = min(recorded_limit, align_up(max(32, max_verified_kernel_stack), 32))
//! ```
//!
//! Whenever any kernel cannot be statically bounded (missing stack record, frame-only record,
//! `0xffff_ffff` unbounded sentinel, indirect/unresolved external call on any entry or reachable
//! callee, malformed cubin, or recursive call graph), when a codec Green Context partition is
//! requested without supplying the codec cubin, or when `target >= recorded_limit`, the recorded
//! driver limit is left untouched across all contexts.

use std::collections::{HashMap, HashSet};

/// `CUlimit` id of `CU_LIMIT_STACK_SIZE`.
pub(super) const STACK_LIMIT_ID: usize = 0;

/// Environment variable read when `LoadOptions::cuda_stack_limit` is absent.
pub const STACK_LIMIT_ENV: &str = "FLARE_CUDA_STACK_LIMIT";

/// Largest explicit override accepted (1 MiB per thread); larger values are almost certainly a typo.
const MAX_STACK_LIMIT: usize = 1 << 20;

/// Minimum non-zero per-thread stack size (in bytes) chosen by automatic ELF64 stack sizing.
/// Matches the CUDA hardware local-memory/warp-stack 32-byte alignment floor so 0-byte kernels
/// still receive a valid non-zero driver allocation without falling back to the 1 KiB default.
pub(super) const MIN_AUTO_STACK_LIMIT: u64 = 32;

/// Alignment granularity (in bytes) for automatic per-thread stack sizing (32-byte hardware
/// local-memory stride).
pub(super) const AUTO_STACK_ALIGNMENT: u64 = 32;

/// Outcome of automatic ELF64 cubin stack-limit sizing when a core's stack limit is lowered.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct AutoStackLimit {
    /// New `CU_LIMIT_STACK_SIZE` in bytes per thread (strictly less than `recorded`).
    pub(super) target: usize,
    /// Largest statically verified per-thread stack requirement across all verified kernels.
    pub(super) max_verified: u64,
    /// Kernel symbol achieving `max_verified` (empty only if zero kernels).
    pub(super) max_symbol: String,
    /// Original `CU_LIMIT_STACK_SIZE` recorded in the core's context limits.
    pub(super) recorded: usize,
}

/// Parse an explicit override: a positive number of bytes per thread, at most 1 MiB.
pub fn parse_stack_limit(value: &str) -> Result<usize, String> {
    let bytes: usize = value
        .trim()
        .parse()
        .map_err(|_| format!("CUDA stack limit must be a number of bytes per thread, got {value:?}"))?;
    if bytes == 0 || bytes > MAX_STACK_LIMIT {
        return Err(format!(
            "CUDA stack limit must be between 1 and {MAX_STACK_LIMIT} bytes per thread, got {bytes}"
        ));
    }
    Ok(bytes)
}

/// The explicit override in effect: the option when given, else a nonempty environment value.
pub(super) fn resolve_stack_limit(
    option: Option<usize>,
    environment: Option<&str>,
) -> crate::Result<Option<usize>> {
    if let Some(bytes) = option {
        return Ok(Some(parse_stack_limit(&bytes.to_string())?));
    }
    match environment.map(str::trim) {
        None | Some("") => Ok(None),
        Some(value) => parse_stack_limit(value)
            .map(Some)
            .map_err(|error| format!("{STACK_LIMIT_ENV}: {error}").into()),
    }
}

/// The context limits with the stack entry replaced (or prepended) by `bytes`.
pub(super) fn with_stack_limit(limits: &[[usize; 2]], bytes: usize) -> Vec<[usize; 2]> {
    let mut limits: Vec<_> = limits
        .iter()
        .copied()
        .filter(|[id, _]| *id != STACK_LIMIT_ID)
        .collect();
    // Place the stack entry first, matching recorded cores, so it applies before other limits.
    limits.insert(0, [STACK_LIMIT_ID, bytes]);
    limits
}

/// The recorded stack limit, if the core records one.
pub(super) fn recorded_stack_limit(limits: &[[usize; 2]]) -> Option<usize> {
    limits
        .iter()
        .find(|[id, _]| *id == STACK_LIMIT_ID)
        .map(|[_, value]| *value)
}

/// Align a verified stack requirement up to the automatic 32-byte floor/stride.
pub(super) fn align_auto_stack_limit(max_verified: u64) -> Option<usize> {
    let needed = max_verified.max(MIN_AUTO_STACK_LIMIT);
    let aligned = needed.checked_add(AUTO_STACK_ALIGNMENT - 1)? & !(AUTO_STACK_ALIGNMENT - 1);
    usize::try_from(aligned).ok()
}

/// Per-thread stack bytes of each kernel in one cubin, keyed by symbol; `None` marks a symbol
/// whose call-tree stack requirement cannot be bounded statically.
pub(super) type StackNeeds = HashMap<String, Option<u64>>;

const SHT_SYMTAB: u32 = 2;
const SHT_NOBITS: u32 = 8;
const SHT_CUDA_INFO: u32 = 0x7000_0000;
const SHT_CUDA_CALLGRAPH: u32 = 0x7000_0001;
const SHT_CUDA_PROTOTYPE: u32 = 0x7000_0002;
const EIFMT_SVAL: u8 = 4;
// CUDA ELF ABI attribute codes verified against CUDA 13.2 `cuobjdump --dump-elf` on sm_120:
// 0x0f = EIATTR_EXTERNS, 0x11 = EIATTR_FRAME_SIZE, 0x12 = EIATTR_MIN_STACK_SIZE,
// 0x1e = EIATTR_CRS_STACK_SIZE, 0x23 = EIATTR_MAX_STACK_SIZE.
const EIATTR_EXTERNS: u8 = 0x0f;
const EIATTR_FRAME_SIZE: u8 = 0x11;
const EIATTR_MIN_STACK_SIZE: u8 = 0x12;
const EIATTR_CRS_STACK_SIZE: u8 = 0x1e;
const EIATTR_MAX_STACK_SIZE: u8 = 0x23;
const CG_DIRECT_SENTINEL: u32 = 0xffff_ffff;
const CG_SUBSECTION_MIN: u32 = 0xffff_fff0;
const UNBOUNDED_SENTINEL: u32 = 0xffff_ffff;
const STB_GLOBAL: u8 = 1;
const STB_WEAK: u8 = 2;
const STT_FUNC: u8 = 2;

struct Section<'a> {
    name: &'a [u8],
    kind: u32,
    link: u32,
    data: &'a [u8],
    size: u64,
}

#[derive(Default, Clone, Copy)]
struct SymbolStack {
    frame: Option<u64>,
    min_stack: Option<u64>,
    max_stack: Option<u64>,
    unbounded: bool,
}

impl SymbolStack {
    fn record_frame(&mut self, value: u32) {
        if value == UNBOUNDED_SENTINEL {
            self.unbounded = true;
        } else {
            let v = u64::from(value);
            self.frame = Some(self.frame.map_or(v, |prev| prev.max(v)));
        }
    }

    fn record_min(&mut self, value: u32) {
        if value == UNBOUNDED_SENTINEL {
            self.unbounded = true;
        } else {
            let v = u64::from(value);
            self.min_stack = Some(self.min_stack.map_or(v, |prev| prev.max(v)));
        }
    }

    fn record_max(&mut self, value: u32) {
        if value == UNBOUNDED_SENTINEL {
            self.unbounded = true;
        } else {
            let v = u64::from(value);
            self.max_stack = Some(self.max_stack.map_or(v, |prev| prev.max(v)));
        }
    }

    /// Own frame size for callee DAG path accumulation (prefers `frame`, falling back to
    /// `max_stack`/`min_stack` only when `frame` is absent).
    fn own_frame(&self) -> Option<u64> {
        if self.unbounded {
            return None;
        }
        self.frame.or(self.max_stack).or(self.min_stack)
    }

    /// Static call-tree bound for an entry symbol. Requires `EIATTR_MIN_STACK_SIZE` or
    /// `EIATTR_MAX_STACK_SIZE` (frame-only records exclude callees and return `None`).
    fn entry_bound(&self) -> Option<u64> {
        if self.unbounded {
            return None;
        }
        let call_tree = match (self.min_stack, self.max_stack) {
            (Some(a), Some(b)) => a.max(b),
            (Some(a), None) | (None, Some(a)) => a,
            (None, None) => return None,
        };
        Some(self.frame.map_or(call_tree, |f| call_tree.max(f)))
    }
}

fn read<const N: usize>(image: &[u8], offset: usize) -> Result<[u8; N], String> {
    offset
        .checked_add(N)
        .and_then(|end| image.get(offset..end))
        .map(|bytes| bytes.try_into().unwrap())
        .ok_or_else(|| "cubin is truncated".to_owned())
}

fn u16_at(image: &[u8], offset: usize) -> Result<u16, String> {
    read::<2>(image, offset).map(u16::from_le_bytes)
}

fn u32_at(image: &[u8], offset: usize) -> Result<u32, String> {
    read::<4>(image, offset).map(u32::from_le_bytes)
}

fn u64_at(image: &[u8], offset: usize) -> Result<u64, String> {
    read::<8>(image, offset).map(u64::from_le_bytes)
}

fn c_string(table: &[u8], offset: usize) -> Result<&[u8], String> {
    let tail = table
        .get(offset..)
        .ok_or("cubin string offset out of range")?;
    let end = tail
        .iter()
        .position(|&b| b == 0)
        .ok_or("cubin string is unterminated")?;
    Ok(&tail[..end])
}

fn sections(image: &[u8]) -> Result<Vec<Section<'_>>, String> {
    if !image.starts_with(b"\x7fELF") || image.get(4) != Some(&2) || image.get(5) != Some(&1) {
        return Err("module image is not a little-endian ELF64 cubin".into());
    }
    let table = usize::try_from(u64_at(image, 0x28)?).map_err(|_| "cubin section table overflows")?;
    let entry = u16_at(image, 0x3a)? as usize;
    let count = u16_at(image, 0x3c)? as usize;
    let names = u16_at(image, 0x3e)? as usize;
    if entry < 64 || names >= count {
        return Err("cubin section table is malformed".into());
    }
    let mut raw = Vec::with_capacity(count);
    for index in 0..count {
        let header = table
            .checked_add(
                index
                    .checked_mul(entry)
                    .ok_or("cubin section table overflows")?,
            )
            .ok_or("cubin section table overflows")?;
        let (name, kind) = (u32_at(image, header)?, u32_at(image, header + 4)?);
        let (offset, size) = (u64_at(image, header + 24)?, u64_at(image, header + 32)?);
        let link = u32_at(image, header + 40)?;
        // NOBITS sections occupy no file bytes; only their size matters.
        let data = if kind == SHT_NOBITS {
            &image[0..0]
        } else {
            let start = usize::try_from(offset).map_err(|_| "cubin section offset overflows")?;
            let end = usize::try_from(offset.checked_add(size).ok_or("cubin section overflows")?)
                .map_err(|_| "cubin section overflows")?;
            image
                .get(start..end)
                .ok_or("cubin section lies outside the image")?
        };
        raw.push((name, kind, link, data, size));
    }
    let strings = raw[names].3;
    raw.into_iter()
        .map(|(name, kind, link, data, size)| {
            Ok(Section {
                name: c_string(strings, name as usize)?,
                kind,
                link,
                data,
                size,
            })
        })
        .collect()
}

fn symbol_entry<'a>(
    symtab: &[u8],
    strtab: &'a [u8],
    index: u32,
) -> Result<(&'a [u8], u8, u16), String> {
    let entry = (index as usize)
        .checked_mul(24)
        .ok_or("cubin symbol index overflows")?;
    let name_off = u32_at(symtab, entry)? as usize;
    let info = *symtab
        .get(entry + 4)
        .ok_or("cubin symbol entry is truncated")?;
    let shndx = u16_at(symtab, entry + 6)?;
    Ok((c_string(strtab, name_off)?, info, shndx))
}

fn symbol_name<'a>(symtab: &[u8], strtab: &'a [u8], index: u32) -> Result<&'a [u8], String> {
    symbol_entry(symtab, strtab, index).map(|(name, _, _)| name)
}

fn symbol_count(symtab: &[u8]) -> Result<usize, String> {
    if symtab.len() % 24 != 0 {
        return Err("cubin symbol table has misaligned length".into());
    }
    Ok(symtab.len() / 24)
}

/// Read the per-thread stack requirement of every function symbol in a cubin.
pub(super) fn kernel_stack_needs(image: &[u8]) -> Result<StackNeeds, String> {
    let sections = sections(image)?;
    let symtab = sections
        .iter()
        .find(|s| s.kind == SHT_SYMTAB)
        .ok_or("cubin has no symbol table")?;
    let sym_count = symbol_count(symtab.data)?;
    let strtab = sections
        .get(symtab.link as usize)
        .ok_or("cubin symbol table has no string table")?
        .data;

    let mut stack: HashMap<u32, SymbolStack> = HashMap::new();
    for info in sections
        .iter()
        .filter(|s| s.kind == SHT_CUDA_INFO && s.name == b".nv.info")
    {
        let data = info.data;
        let mut at = 0usize;
        while at < data.len() {
            let format = data[at];
            let attribute = *data.get(at + 1).ok_or("cubin .nv.info is truncated")?;
            let value = u16_at(data, at + 2)? as usize;
            at = at.checked_add(4).ok_or("cubin .nv.info offset overflows")?;
            if format == EIFMT_SVAL {
                let end = at
                    .checked_add(value)
                    .ok_or("cubin .nv.info record overflows")?;
                let payload = data.get(at..end).ok_or("cubin .nv.info is truncated")?;
                if matches!(
                    attribute,
                    EIATTR_FRAME_SIZE | EIATTR_MIN_STACK_SIZE | EIATTR_MAX_STACK_SIZE
                ) {
                    if payload.len() != 8 {
                        return Err("cubin stack record has an unexpected size".into());
                    }
                    let symbol = u32_at(payload, 0)?;
                    let bytes = u32_at(payload, 4)?;
                    let entry = stack.entry(symbol).or_default();
                    match attribute {
                        EIATTR_FRAME_SIZE => entry.record_frame(bytes),
                        EIATTR_MIN_STACK_SIZE => entry.record_min(bytes),
                        EIATTR_MAX_STACK_SIZE => entry.record_max(bytes),
                        _ => unreachable!(),
                    }
                }
                at = end;
            } else if !(1..=3).contains(&format) {
                return Err(format!("cubin .nv.info record format {format} is unknown"));
            }
        }
    }

    // Per-function .nv.info.<fn>: detect unbounded CRS stack sentinels and unresolved external
    // calls (allowing CUDA's non-returning fatal trap `__assertfail`).
    let mut unbounded_fns: HashSet<&[u8]> = HashSet::new();
    for info in sections
        .iter()
        .filter(|s| s.kind == SHT_CUDA_INFO && s.name.starts_with(b".nv.info."))
    {
        let fn_name = &info.name[b".nv.info.".len()..];
        let data = info.data;
        let mut at = 0usize;
        while at < data.len() {
            let format = data[at];
            let attribute = *data.get(at + 1).ok_or("cubin .nv.info.<fn> is truncated")?;
            let value = u16_at(data, at + 2)? as usize;
            at = at
                .checked_add(4)
                .ok_or("cubin .nv.info.<fn> offset overflows")?;
            if format == EIFMT_SVAL {
                let end = at
                    .checked_add(value)
                    .ok_or("cubin .nv.info.<fn> record overflows")?;
                let payload = data
                    .get(at..end)
                    .ok_or("cubin .nv.info.<fn> is truncated")?;
                if attribute == EIATTR_CRS_STACK_SIZE {
                    if payload.len() != 4 {
                        return Err("cubin CRS stack record has an unexpected size".into());
                    }
                    if u32_at(payload, 0)? == UNBOUNDED_SENTINEL {
                        unbounded_fns.insert(fn_name);
                    }
                } else if attribute == EIATTR_EXTERNS {
                    if payload.len() % 4 != 0 {
                        return Err("cubin EIATTR_EXTERNS payload has misaligned length".into());
                    }
                    for chunk in payload.chunks_exact(4) {
                        let ext_idx = u32_at(chunk, 0)?;
                        let (ext_name, _, ext_shndx) = symbol_entry(symtab.data, strtab, ext_idx)?;
                        if ext_name != b"__assertfail" && ext_shndx == 0 {
                            unbounded_fns.insert(fn_name);
                        }
                    }
                }
                at = end;
            } else if !(1..=3).contains(&format) {
                return Err(format!(
                    "cubin .nv.info.<fn> record format {format} is unknown"
                ));
            }
        }
    }

    // Indirect-call prototype sections prevent static call-tree bounding.
    let mut unbounded_calls = sections.iter().any(|s| s.kind == SHT_CUDA_PROTOTYPE);

    // Direct call-graph edges: nvcc emits empty `(0, 0xffff_ffff..0xffff_fffc)` subsection
    // headers even on ordinary cubins; only non-header entries under non-direct subsections
    // (such as CG_PROTO 0xffff_fffe or CG_ICALL 0xffff_fffd) mark indirect calls unbounded.
    let mut edges: HashMap<u32, Vec<u32>> = HashMap::new();
    for graph in sections.iter().filter(|s| s.kind == SHT_CUDA_CALLGRAPH) {
        if graph.data.len() % 8 != 0 {
            return Err("cubin .nv.callgraph section has misaligned length".into());
        }
        let mut subsection: Option<u32> = None;
        for pair in graph.data.chunks_exact(8) {
            let (caller, callee) = (u32_at(pair, 0)?, u32_at(pair, 4)?);
            if caller == 0 {
                if callee < CG_SUBSECTION_MIN {
                    return Err("cubin .nv.callgraph has an invalid subsection header".into());
                }
                subsection = Some(callee);
                continue;
            }
            // Legacy/synthetic graphs without leading headers default to direct edges when
            // `subsection` is None and callee is a valid symbol index.
            let in_direct = subsection.is_none_or(|sub| sub == CG_DIRECT_SENTINEL);
            if !in_direct || callee >= CG_SUBSECTION_MIN {
                unbounded_calls = true;
                continue;
            }
            if (caller as usize) >= sym_count || (callee as usize) >= sym_count {
                return Err("cubin .nv.callgraph symbol index is out of range".into());
            }
            if symbol_name(symtab.data, strtab, callee)? == b"__assertfail" {
                continue;
            }
            edges.entry(caller).or_default().push(callee);
        }
    }
    let recursive = has_cycle(&edges);

    let mut local: HashMap<&[u8], u64> = HashMap::new();
    for section in &sections {
        if let Some(name) = section.name.strip_prefix(b".nv.local.") {
            let entry = local.entry(name).or_default();
            *entry = entry
                .checked_add(section.size)
                .ok_or("cubin local memory size overflows")?;
        }
    }

    let mut needs = StackNeeds::new();
    for (&symbol, rec) in &stack {
        let name = symbol_name(symtab.data, strtab, symbol)?;
        let need = if unbounded_calls || recursive || unbounded_fns.contains(name) {
            None
        } else if let Some(entry_bound) = rec.entry_bound() {
            let local_bytes = local.get(name).copied().unwrap_or(0);
            let direct_bound = entry_bound
                .checked_add(local_bytes)
                .ok_or("cubin kernel stack requirement overflows")?;
            if edges.get(&symbol).is_none_or(Vec::is_empty) {
                Some(direct_bound)
            } else {
                // Verify every reachable direct callee has a bounded frame and no unbounded
                // per-function metadata (CRS sentinel or unresolved externs), accumulating the
                // worst-case DAG path sum as a lower floor on the call-tree stack bound.
                dag_max_stack(
                    symbol,
                    &edges,
                    &stack,
                    &local,
                    &unbounded_fns,
                    symtab.data,
                    strtab,
                )?
                .map(|dag_bytes| direct_bound.max(dag_bytes))
            }
        } else {
            None
        };
        let key = String::from_utf8_lossy(name).into_owned();
        needs
            .entry(key)
            .and_modify(|existing| {
                *existing = match (*existing, need) {
                    (Some(a), Some(b)) => Some(a.max(b)),
                    _ => None,
                };
            })
            .or_insert(need);
    }
    Ok(needs)
}

/// Compute the maximum static stack sum along all direct-call DAG paths starting at `root`,
/// returning `Ok(None)` if any reachable node lacks a bounded frame size or carries unbounded
/// per-function metadata (`EIATTR_CRS_STACK_SIZE = 0xffff_ffff` or unresolved `EIATTR_EXTERNS`).
fn dag_max_stack(
    root: u32,
    edges: &HashMap<u32, Vec<u32>>,
    stack: &HashMap<u32, SymbolStack>,
    local: &HashMap<&[u8], u64>,
    unbounded_fns: &HashSet<&[u8]>,
    symtab: &[u8],
    strtab: &[u8],
) -> Result<Option<u64>, String> {
    fn visit(
        node: u32,
        edges: &HashMap<u32, Vec<u32>>,
        stack: &HashMap<u32, SymbolStack>,
        local: &HashMap<&[u8], u64>,
        unbounded_fns: &HashSet<&[u8]>,
        symtab: &[u8],
        strtab: &[u8],
        memo: &mut HashMap<u32, Option<u64>>,
    ) -> Result<Option<u64>, String> {
        if let Some(&cached) = memo.get(&node) {
            return Ok(cached);
        }
        let Some(own_frame) = stack.get(&node).and_then(SymbolStack::own_frame) else {
            memo.insert(node, None);
            return Ok(None);
        };
        let name = symbol_name(symtab, strtab, node)?;
        if unbounded_fns.contains(name) {
            memo.insert(node, None);
            return Ok(None);
        }
        let own = own_frame
            .checked_add(local.get(name).copied().unwrap_or(0))
            .ok_or("cubin kernel stack requirement overflows")?;
        let mut max_child = 0u64;
        if let Some(callees) = edges.get(&node) {
            for &callee in callees {
                let Some(child) =
                    visit(callee, edges, stack, local, unbounded_fns, symtab, strtab, memo)?
                else {
                    memo.insert(node, None);
                    return Ok(None);
                };
                max_child = max_child.max(child);
            }
        }
        let total = own
            .checked_add(max_child)
            .ok_or("cubin call-tree stack requirement overflows")?;
        memo.insert(node, Some(total));
        Ok(Some(total))
    }

    let mut memo = HashMap::new();
    visit(root, edges, stack, local, unbounded_fns, symtab, strtab, &mut memo)
}

/// Return the names of all defined global or weak function symbols
/// (`STB_GLOBAL | STB_WEAK` + `STT_FUNC`, `shndx != 0`) in a cubin, used to verify auxiliary
/// modules (such as `kv_codec_gpu`) whose entry kernels are loaded dynamically rather than
/// listed in `core.functions`.
pub(super) fn global_kernel_symbols(image: &[u8]) -> Result<Vec<String>, String> {
    let sections = sections(image)?;
    let symtab = sections
        .iter()
        .find(|s| s.kind == SHT_SYMTAB)
        .ok_or("cubin has no symbol table")?;
    let count = symbol_count(symtab.data)?;
    let strtab = sections
        .get(symtab.link as usize)
        .ok_or("cubin symbol table has no string table")?
        .data;
    let mut symbols = Vec::new();
    for idx in 1..count {
        let (name, info, shndx) = symbol_entry(symtab.data, strtab, idx as u32)?;
        let bind = info >> 4;
        let kind = info & 0x0f;
        if matches!(bind, STB_GLOBAL | STB_WEAK) && kind == STT_FUNC && shndx != 0 && !name.is_empty() {
            symbols.push(String::from_utf8_lossy(name).into_owned());
        }
    }
    Ok(symbols)
}

fn has_cycle(edges: &HashMap<u32, Vec<u32>>) -> bool {
    // Iterative three-colour depth-first search.
    let (mut done, mut open) = (HashSet::new(), HashSet::new());
    for &start in edges.keys() {
        if done.contains(&start) {
            continue;
        }
        let mut path = vec![(start, 0usize)];
        open.insert(start);
        while let Some((node, next)) = path.last_mut() {
            let node = *node;
            match edges.get(&node).and_then(|callees| callees.get(*next)) {
                Some(&callee) => {
                    *next += 1;
                    if open.contains(&callee) {
                        return true;
                    }
                    if !done.contains(&callee) {
                        open.insert(callee);
                        path.push((callee, 0));
                    }
                }
                None => {
                    open.remove(&node);
                    done.insert(node);
                    path.pop();
                }
            }
        }
    }
    false
}

/// The largest stack requirement `(bytes, symbol)` among `registered` kernels
/// (`(symbol, needs of its module)`), or an error naming the first kernel whose requirement
/// cannot be bounded.
pub(super) fn registered_stack_need<'a>(
    registered: impl IntoIterator<Item = (&'a str, Result<&'a StackNeeds, &'a String>)>,
) -> Result<Option<(u64, String)>, String> {
    let mut largest: Option<(u64, String)> = None;
    for (symbol, needs) in registered {
        let needs = needs.map_err(|error| format!("kernel {symbol}: {error}"))?;
        match needs.get(symbol) {
            Some(Some(bytes)) => {
                if largest.as_ref().is_none_or(|(prev, _)| *bytes > *prev) {
                    largest = Some((*bytes, symbol.to_owned()));
                }
            }
            Some(None) => {
                return Err(format!(
                    "kernel {symbol} has an unbounded stack requirement"
                ));
            }
            None => {
                return Err(format!(
                    "kernel {symbol} has no stack record in its module"
                ));
            }
        }
    }
    Ok(largest)
}

/// Refuse an explicit stack override below the largest verified requirement of the registered
/// kernels, or whenever any kernel's stack cannot be statically bounded.
pub(super) fn check_stack_limit(
    limit: usize,
    rank: usize,
    need: &Result<Option<(u64, String)>, String>,
) -> crate::Result<()> {
    match need {
        Ok(None) => Ok(()),
        Ok(Some((bytes, _))) if *bytes <= limit as u64 => Ok(()),
        Ok(Some((bytes, symbol))) => Err(format!(
            "CUDA stack limit {limit} B is below rank {rank}'s largest kernel stack {bytes} B \
             ({symbol}); use at least {bytes} or drop the override"
        )
        .into()),
        Err(error) => Err(format!(
            "CUDA stack limit {limit} B refused: rank {rank}'s kernel stack cannot be bounded ({error})"
        )
        .into()),
    }
}

/// Compute a strictly smaller safe `CU_LIMIT_STACK_SIZE` from statically bounded kernel stack
/// requirements.
///
/// Returns `None` (leaving the recorded driver limit untouched) when:
/// - `recorded_limits` does not record a `CU_LIMIT_STACK_SIZE` entry,
/// - no functions are registered,
/// - any kernel's stack cannot be statically bounded (missing record, frame-only record,
///   malformed cubin, indirect/external call, or recursive call graph), or
/// - `align_up(max(32, max_verified), 32) >= recorded_limit`.
pub(super) fn automatic_stack_limit(
    recorded_limits: &[[usize; 2]],
    need: &Result<Option<(u64, String)>, String>,
) -> Option<AutoStackLimit> {
    let recorded = recorded_stack_limit(recorded_limits)?;
    let Ok(Some((max_verified, max_symbol))) = need else {
        return None;
    };
    let aligned_usize = align_auto_stack_limit(*max_verified)?;
    let target = recorded.min(aligned_usize);
    if target >= recorded {
        return None;
    }
    Some(AutoStackLimit {
        target,
        max_verified: *max_verified,
        max_symbol: max_symbol.clone(),
        recorded,
    })
}

/// Evaluate the largest verified stack requirement across `core.functions` using pre-parsed
/// per-module `StackNeeds`, plus an optional auxiliary cubin (`kv_codec_gpu`) when GPU codec
/// compression shares the context's `CU_LIMIT_STACK_SIZE`.
pub(super) fn analyze_stack_need_from_needs(
    core: &super::Core,
    stack_needs: &HashMap<&str, Result<StackNeeds, String>>,
    shared_codec_cubin: Option<&[u8]>,
) -> Result<Option<(u64, String)>, String> {
    if core.functions.is_empty() {
        return Ok(None);
    }
    let missing_module = "module is missing from loaded cubins".to_owned();
    let mut largest = registered_stack_need(core.functions.iter().map(|function| {
        let entry = match stack_needs.get(function.module.as_str()) {
            Some(result) => result.as_ref(),
            None => Err(&missing_module),
        };
        (function.symbol.as_str(), entry)
    }))?;

    if let Some(codec_image) = shared_codec_cubin {
        let codec_symbols = global_kernel_symbols(codec_image)?;
        if codec_symbols.is_empty() {
            return Err("GPU codec cubin has no global kernel symbols".to_owned());
        }
        let codec_needs = kernel_stack_needs(codec_image)?;
        let codec_max = registered_stack_need(
            codec_symbols
                .iter()
                .map(|sym| (sym.as_str(), Ok(&codec_needs))),
        )?
        .ok_or_else(|| "GPU codec cubin has no stack records".to_owned())?;
        if largest.as_ref().is_none_or(|(prev, _)| codec_max.0 > *prev) {
            largest = Some(codec_max);
        }
    }

    Ok(largest)
}

/// Analyze already-loaded ELF64 cubin images referenced by `core.functions` (and optionally an
/// extra auxiliary cubin such as `kv_codec_gpu` when it executes on the base CUDA context).
pub(super) fn analyze_core_stack_need_from_images(
    core: &super::Core,
    module_images: &HashMap<&str, &[u8]>,
    shared_codec_cubin: Option<&[u8]>,
) -> Result<Option<(u64, String)>, String> {
    if core.functions.is_empty() {
        return Ok(None);
    }
    let used_modules: HashSet<&str> = core
        .functions
        .iter()
        .map(|function| function.module.as_str())
        .collect();
    let mut stack_needs: HashMap<&str, Result<StackNeeds, String>> =
        HashMap::with_capacity(used_modules.len());
    for module_name in used_modules {
        let parsed = match module_images.get(module_name) {
            Some(image) => kernel_stack_needs(image),
            None => Err("module is missing from loaded cubins".to_owned()),
        };
        stack_needs.insert(module_name, parsed);
    }
    analyze_stack_need_from_needs(core, &stack_needs, shared_codec_cubin)
}

#[cfg(test)]
pub(super) fn analyze_core_stack_limit_from_images(
    core: &super::Core,
    module_images: &HashMap<&str, &[u8]>,
    shared_codec_cubin: Option<&[u8]>,
) -> Option<AutoStackLimit> {
    if core.functions.is_empty() || recorded_stack_limit(&core.context.limits).is_none() {
        return None;
    }
    let need = analyze_core_stack_need_from_images(core, module_images, shared_codec_cubin);
    automatic_stack_limit(&core.context.limits, &need)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TestCubin<'a> {
        symbols: &'a [(&'a str, u8, u16)],
        records: &'a [(u8, u32, u32)],
        calls: &'a [(u32, u32)],
        locals: &'a [(&'a str, u64)],
        fn_infos: &'a [(&'a str, &'a [(u8, &'a [u8])])],
        include_prototype: bool,
        raw_callgraph: Option<&'a [u8]>,
    }

    fn build_cubin(spec: &TestCubin<'_>) -> Vec<u8> {
        let mut strtab = vec![0u8];
        let mut symtab = vec![0u8; 24]; // null symbol 0
        for &(name, info, shndx) in spec.symbols {
            let offset = strtab.len() as u32;
            strtab.extend_from_slice(name.as_bytes());
            strtab.push(0);
            let mut entry = [0u8; 24];
            entry[0..4].copy_from_slice(&offset.to_le_bytes());
            entry[4] = info;
            entry[6..8].copy_from_slice(&shndx.to_le_bytes());
            symtab.extend_from_slice(&entry);
        }
        let mut info = Vec::new();
        // Exercise non-SVAL attributes alongside stack records so the walker skips them cleanly.
        info.extend_from_slice(&[1, 0x04, 0, 0]);
        for &(attribute, symbol, bytes) in spec.records {
            info.extend_from_slice(&[EIFMT_SVAL, attribute, 8, 0]);
            info.extend_from_slice(&symbol.to_le_bytes());
            info.extend_from_slice(&bytes.to_le_bytes());
        }
        let callgraph = if let Some(raw) = spec.raw_callgraph {
            raw.to_vec()
        } else {
            let mut buf = Vec::new();
            for &(caller, callee) in spec.calls {
                buf.extend_from_slice(&caller.to_le_bytes());
                buf.extend_from_slice(&callee.to_le_bytes());
            }
            buf
        };
        let mut shstrtab = vec![0u8];
        let mut add_name = |name: &str| -> u32 {
            let offset = shstrtab.len() as u32;
            shstrtab.extend_from_slice(name.as_bytes());
            shstrtab.push(0);
            offset
        };
        let mut sections: Vec<(u32, u32, u32, Vec<u8>, u64)> = vec![
            (0, 0, 0, vec![], 0), // null section 0
            (add_name(".strtab"), 3, 0, strtab.clone(), strtab.len() as u64),
            (add_name(".symtab"), SHT_SYMTAB, 1, symtab.clone(), symtab.len() as u64),
            (add_name(".nv.info"), SHT_CUDA_INFO, 0, info.clone(), info.len() as u64),
        ];
        if !callgraph.is_empty() {
            sections.push((
                add_name(".nv.callgraph"),
                SHT_CUDA_CALLGRAPH,
                0,
                callgraph.clone(),
                callgraph.len() as u64,
            ));
        }
        if spec.include_prototype {
            let proto = [0u8; 8];
            sections.push((
                add_name(".nv.prototype"),
                SHT_CUDA_PROTOTYPE,
                0,
                proto.to_vec(),
                proto.len() as u64,
            ));
        }
        for &(fn_name, attrs) in spec.fn_infos {
            let mut fn_info = Vec::new();
            for &(attr, payload) in attrs {
                fn_info.extend_from_slice(&[EIFMT_SVAL, attr]);
                fn_info.extend_from_slice(&(payload.len() as u16).to_le_bytes());
                fn_info.extend_from_slice(payload);
            }
            sections.push((
                add_name(&format!(".nv.info.{fn_name}")),
                SHT_CUDA_INFO,
                0,
                fn_info.clone(),
                fn_info.len() as u64,
            ));
        }
        for &(name, size) in spec.locals {
            sections.push((
                add_name(&format!(".nv.local.{name}")),
                SHT_NOBITS,
                0,
                vec![],
                size,
            ));
        }
        let shstr_index = sections.len() as u16;
        let shstr_name = add_name(".shstrtab");
        sections.push((shstr_name, 3, 0, shstrtab.clone(), shstrtab.len() as u64));

        let mut image = vec![0u8; 64];
        image[0..4].copy_from_slice(b"\x7fELF");
        image[4] = 2;
        image[5] = 1;
        let mut offsets = Vec::with_capacity(sections.len());
        for (_, _, _, data, _) in &sections {
            offsets.push(image.len() as u64);
            image.extend_from_slice(data);
        }
        let table = image.len() as u64;
        for ((name, kind, link, _, size), offset) in sections.into_iter().zip(offsets) {
            let mut header = [0u8; 64];
            header[0..4].copy_from_slice(&name.to_le_bytes());
            header[4..8].copy_from_slice(&kind.to_le_bytes());
            header[24..32].copy_from_slice(&offset.to_le_bytes());
            header[32..40].copy_from_slice(&size.to_le_bytes());
            header[40..44].copy_from_slice(&link.to_le_bytes());
            image.extend_from_slice(&header);
        }
        image[0x28..0x30].copy_from_slice(&table.to_le_bytes());
        image[0x3a..0x3c].copy_from_slice(&64u16.to_le_bytes());
        image[0x3c..0x3e].copy_from_slice(&(shstr_index + 1).to_le_bytes());
        image[0x3e..0x40].copy_from_slice(&shstr_index.to_le_bytes());
        image
    }

    fn cubin(
        symbols: &[&str],
        records: &[(u8, u32, u32)],
        calls: &[(u32, u32)],
        locals: &[(&str, u64)],
    ) -> Vec<u8> {
        let syms: Vec<(&str, u8, u16)> = symbols
            .iter()
            .map(|&name| (name, (STB_GLOBAL << 4) | STT_FUNC, 1))
            .collect();
        build_cubin(&TestCubin {
            symbols: &syms,
            records,
            calls,
            locals,
            fn_infos: &[],
            include_prototype: false,
            raw_callgraph: None,
        })
    }

    #[test]
    fn replaces_only_the_stack_entry() {
        let recorded = [[0, 1024], [1, 9_240_576], [2, 8 << 20], [6, 25_165_824]];
        assert_eq!(recorded_stack_limit(&recorded), Some(1024));
        let limits = with_stack_limit(&recorded, 192);
        assert_eq!(
            limits,
            [[0, 192], [1, 9_240_576], [2, 8 << 20], [6, 25_165_824]]
        );
        assert_eq!(with_stack_limit(&[[1, 7]], 192), [[0, 192], [1, 7]]);
        assert_eq!(recorded_stack_limit(&[[1, 7]]), None);
    }

    #[test]
    fn reads_min_max_frame_local_and_rejects_frame_only_entry() {
        // Symbols 1..=4:
        // 1: layer_kernel (frame 64, min 64) calls helper (frame 128) -> DAG sum 192.
        // 2: small_kernel (frame 40, min 32, max 48) + 16 B local -> 64.
        // 3: helper (frame-only 128) -> unbounded as an entry point, usable as a callee frame.
        let image = cubin(
            &["layer_kernel", "small_kernel", "helper"],
            &[
                (EIATTR_FRAME_SIZE, 1, 64),
                (EIATTR_MIN_STACK_SIZE, 1, 64),
                (EIATTR_FRAME_SIZE, 2, 40),
                (EIATTR_MIN_STACK_SIZE, 2, 32),
                (EIATTR_MAX_STACK_SIZE, 2, 48),
                (EIATTR_FRAME_SIZE, 3, 128),
            ],
            &[
                (0, 0xffff_ffff),
                (1, 3),
                (0, 0xffff_fffe),
                (0, 0xffff_fffd),
                (0, 0xffff_fffc),
            ],
            &[("small_kernel", 16)],
        );
        let needs = kernel_stack_needs(&image).unwrap();
        assert_eq!(needs["layer_kernel"], Some(192));
        assert_eq!(needs["small_kernel"], Some(64));
        assert_eq!(
            needs["helper"], None,
            "frame-only record without min/max stack must fail closed"
        );
    }

    #[test]
    fn indirect_calls_prototypes_externs_sentinels_and_duplicates_fail_closed() {
        // Non-empty CG_ICALL (0xffff_fffd) subsection must fail closed.
        let icall = cubin(
            &["k"],
            &[(EIATTR_FRAME_SIZE, 1, 32), (EIATTR_MIN_STACK_SIZE, 1, 32)],
            &[(0, 0xffff_ffff), (0, 0xffff_fffd), (1, 12)],
            &[],
        );
        assert_eq!(kernel_stack_needs(&icall).unwrap()["k"], None);

        // Non-empty CG_PROTO (0xffff_fffe) subsection must fail closed.
        let proto_sub = cubin(
            &["k"],
            &[(EIATTR_FRAME_SIZE, 1, 32), (EIATTR_MIN_STACK_SIZE, 1, 32)],
            &[(0, 0xffff_fffe), (1, 4)],
            &[],
        );
        assert_eq!(kernel_stack_needs(&proto_sub).unwrap()["k"], None);

        // SHT_CUDA_PROTOTYPE section must fail closed.
        let proto_sec = build_cubin(&TestCubin {
            symbols: &[("k", (STB_GLOBAL << 4) | STT_FUNC, 1)],
            records: &[(EIATTR_FRAME_SIZE, 1, 32), (EIATTR_MIN_STACK_SIZE, 1, 32)],
            calls: &[],
            locals: &[],
            fn_infos: &[],
            include_prototype: true,
            raw_callgraph: None,
        });
        assert_eq!(kernel_stack_needs(&proto_sec).unwrap()["k"], None);

        // Misaligned .nv.callgraph must return Err.
        let misaligned = build_cubin(&TestCubin {
            symbols: &[("k", (STB_GLOBAL << 4) | STT_FUNC, 1)],
            records: &[(EIATTR_MIN_STACK_SIZE, 1, 32)],
            calls: &[],
            locals: &[],
            fn_infos: &[],
            include_prototype: false,
            raw_callgraph: Some(&[0u8; 12]),
        });
        assert!(kernel_stack_needs(&misaligned).is_err());

        // 0xffff_ffff unbounded sentinels on MIN_STACK_SIZE, MAX_STACK_SIZE, and CRS_STACK_SIZE.
        let min_sentinel = cubin(&["k"], &[(EIATTR_MIN_STACK_SIZE, 1, UNBOUNDED_SENTINEL)], &[], &[]);
        assert_eq!(kernel_stack_needs(&min_sentinel).unwrap()["k"], None);
        let max_sentinel = cubin(
            &["k"],
            &[
                (EIATTR_MIN_STACK_SIZE, 1, 32),
                (EIATTR_MAX_STACK_SIZE, 1, UNBOUNDED_SENTINEL),
            ],
            &[],
            &[],
        );
        assert_eq!(kernel_stack_needs(&max_sentinel).unwrap()["k"], None);
        let crs_sentinel = build_cubin(&TestCubin {
            symbols: &[("k", (STB_GLOBAL << 4) | STT_FUNC, 1)],
            records: &[(EIATTR_MIN_STACK_SIZE, 1, 32)],
            calls: &[],
            locals: &[],
            fn_infos: &[("k", &[(EIATTR_CRS_STACK_SIZE, &UNBOUNDED_SENTINEL.to_le_bytes())])],
            include_prototype: false,
            raw_callgraph: None,
        });
        assert_eq!(kernel_stack_needs(&crs_sentinel).unwrap()["k"], None);

        // EIATTR_EXTERNS allows `__assertfail` (undef) but fails closed on unknown externs.
        let ext_assert = build_cubin(&TestCubin {
            symbols: &[
                ("k", (STB_GLOBAL << 4) | STT_FUNC, 1),
                ("__assertfail", (STB_GLOBAL << 4) | STT_FUNC, 0),
            ],
            records: &[(EIATTR_MIN_STACK_SIZE, 1, 48)],
            calls: &[(0, 0xffff_ffff), (1, 2)],
            locals: &[],
            fn_infos: &[("k", &[(EIATTR_EXTERNS, &2u32.to_le_bytes())])],
            include_prototype: false,
            raw_callgraph: None,
        });
        assert_eq!(kernel_stack_needs(&ext_assert).unwrap()["k"], Some(48));

        let ext_unknown = build_cubin(&TestCubin {
            symbols: &[
                ("k", (STB_GLOBAL << 4) | STT_FUNC, 1),
                ("mystery_device_fn", (STB_GLOBAL << 4) | STT_FUNC, 0),
            ],
            records: &[(EIATTR_MIN_STACK_SIZE, 1, 48)],
            calls: &[],
            locals: &[],
            fn_infos: &[("k", &[(EIATTR_EXTERNS, &2u32.to_le_bytes())])],
            include_prototype: false,
            raw_callgraph: None,
        });
        assert_eq!(kernel_stack_needs(&ext_unknown).unwrap()["k"], None);

        // Unbounded metadata on a directly-called helper must propagate to the entry kernel.
        let callee_unknown_ext = build_cubin(&TestCubin {
            symbols: &[
                ("entry_k", (STB_GLOBAL << 4) | STT_FUNC, 1),
                ("helper_h", (STB_GLOBAL << 4) | STT_FUNC, 1),
                ("mystery_extern", (STB_GLOBAL << 4) | STT_FUNC, 0),
            ],
            records: &[
                (EIATTR_MIN_STACK_SIZE, 1, 64),
                (EIATTR_FRAME_SIZE, 1, 32),
                (EIATTR_FRAME_SIZE, 2, 32),
            ],
            calls: &[(0, 0xffff_ffff), (1, 2)],
            locals: &[],
            fn_infos: &[("helper_h", &[(EIATTR_EXTERNS, &3u32.to_le_bytes())])],
            include_prototype: false,
            raw_callgraph: None,
        });
        assert_eq!(kernel_stack_needs(&callee_unknown_ext).unwrap()["entry_k"], None);

        let callee_unbounded_crs = build_cubin(&TestCubin {
            symbols: &[
                ("entry_k", (STB_GLOBAL << 4) | STT_FUNC, 1),
                ("helper_h", (STB_GLOBAL << 4) | STT_FUNC, 1),
            ],
            records: &[
                (EIATTR_MIN_STACK_SIZE, 1, 64),
                (EIATTR_FRAME_SIZE, 1, 32),
                (EIATTR_FRAME_SIZE, 2, 32),
            ],
            calls: &[(0, 0xffff_ffff), (1, 2)],
            locals: &[],
            fn_infos: &[("helper_h", &[(EIATTR_CRS_STACK_SIZE, &0xffff_ffffu32.to_le_bytes())])],
            include_prototype: false,
            raw_callgraph: None,
        });
        assert_eq!(kernel_stack_needs(&callee_unbounded_crs).unwrap()["entry_k"], None);

        // Control: helper with bounded CRS=0 and only __assertfail remains bounded.
        let callee_bounded_ctrl = build_cubin(&TestCubin {
            symbols: &[
                ("entry_k", (STB_GLOBAL << 4) | STT_FUNC, 1),
                ("helper_h", (STB_WEAK << 4) | STT_FUNC, 1),
                ("__assertfail", (STB_GLOBAL << 4) | STT_FUNC, 0),
            ],
            records: &[
                (EIATTR_MIN_STACK_SIZE, 1, 64),
                (EIATTR_FRAME_SIZE, 1, 32),
                (EIATTR_FRAME_SIZE, 2, 48),
            ],
            calls: &[(0, 0xffff_ffff), (1, 2)],
            locals: &[],
            fn_infos: &[(
                "helper_h",
                &[
                    (EIATTR_CRS_STACK_SIZE, &0u32.to_le_bytes()),
                    (EIATTR_EXTERNS, &3u32.to_le_bytes()),
                ],
            )],
            include_prototype: false,
            raw_callgraph: None,
        });
        assert_eq!(
            kernel_stack_needs(&callee_bounded_ctrl).unwrap()["entry_k"],
            Some(80)
        );
        // Also verify STB_WEAK function symbols are discovered by global_kernel_symbols.
        assert_eq!(
            global_kernel_symbols(&callee_bounded_ctrl).unwrap(),
            vec!["entry_k".to_owned(), "helper_h".to_owned()]
        );

        // Duplicate symbol names merge conservatively: max(Some, Some), and None always wins.
        let dup_max = cubin(
            &["dup", "dup"],
            &[
                (EIATTR_MIN_STACK_SIZE, 1, 64),
                (EIATTR_MIN_STACK_SIZE, 2, 192),
            ],
            &[],
            &[],
        );
        assert_eq!(kernel_stack_needs(&dup_max).unwrap()["dup"], Some(192));

        let dup_unbounded = cubin(
            &["dup", "dup"],
            &[
                (EIATTR_MIN_STACK_SIZE, 1, 64),
                (EIATTR_FRAME_SIZE, 2, 64), // frame-only -> None must win regardless of hash order
            ],
            &[],
            &[],
        );
        assert_eq!(kernel_stack_needs(&dup_unbounded).unwrap()["dup"], None);
    }

    #[test]
    fn recursion_marks_every_kernel_of_the_module_unbounded() {
        let image = cubin(
            &["a", "b"],
            &[
                (EIATTR_MIN_STACK_SIZE, 1, 16),
                (EIATTR_MIN_STACK_SIZE, 2, 16),
            ],
            &[(0, 0xffff_ffff), (1, 2), (2, 1)],
            &[],
        );
        let needs = kernel_stack_needs(&image).unwrap();
        assert_eq!(needs["a"], None);
        assert_eq!(needs["b"], None);
        let self_call = cubin(
            &["a"],
            &[(EIATTR_MIN_STACK_SIZE, 1, 16)],
            &[(0, 0xffff_ffff), (1, 1)],
            &[],
        );
        assert_eq!(kernel_stack_needs(&self_call).unwrap()["a"], None);
        let chain = cubin(
            &["a", "b", "c"],
            &[
                (EIATTR_FRAME_SIZE, 1, 16),
                (EIATTR_MIN_STACK_SIZE, 1, 16),
                (EIATTR_FRAME_SIZE, 2, 32),
                (EIATTR_FRAME_SIZE, 3, 48),
            ],
            &[(0, 0xffff_ffff), (1, 2), (2, 3), (1, 3)],
            &[],
        );
        assert_eq!(kernel_stack_needs(&chain).unwrap()["a"], Some(96));
    }

    #[test]
    fn malformed_images_are_errors() {
        assert!(kernel_stack_needs(b"not an elf").is_err());
        let mut image = cubin(&["a"], &[(EIATTR_MIN_STACK_SIZE, 1, 16)], &[], &[]);
        image.truncate(image.len() - 40);
        assert!(kernel_stack_needs(&image).is_err());
    }

    #[test]
    fn automatic_sizing_bounds_mxfp4_32b_and_trellismx_p8_184b_to_192b() {
        let recorded = [[STACK_LIMIT_ID, 1024], [1, 9_240_576]];

        for raw_need in [0u32, 16, 32] {
            let mxfp4 = kernel_stack_needs(&cubin(
                &["mxfp4_moe", "unused_heavy"],
                &[
                    (EIATTR_MIN_STACK_SIZE, 1, raw_need),
                    (EIATTR_MIN_STACK_SIZE, 2, 832),
                ],
                &[],
                &[],
            ));
            let need = registered_stack_need([("mxfp4_moe", mxfp4.as_ref())]);
            assert_eq!(need, Ok(Some((u64::from(raw_need), "mxfp4_moe".to_owned()))));
            let auto = automatic_stack_limit(&recorded, &need).expect("should lower 1024 -> 32");
            assert_eq!(
                auto,
                AutoStackLimit {
                    target: 32,
                    max_verified: u64::from(raw_need),
                    max_symbol: "mxfp4_moe".to_owned(),
                    recorded: 1024,
                }
            );
        }

        let p8 = kernel_stack_needs(&cubin(
            &["trellismx_p8_decode", "unused_832"],
            &[
                (EIATTR_MIN_STACK_SIZE, 1, 184),
                (EIATTR_MIN_STACK_SIZE, 2, 832),
            ],
            &[],
            &[],
        ));
        let small = kernel_stack_needs(&cubin(
            &["rmsnorm"],
            &[(EIATTR_MIN_STACK_SIZE, 1, 32)],
            &[],
            &[],
        ));
        let need = registered_stack_need([
            ("trellismx_p8_decode", p8.as_ref()),
            ("rmsnorm", small.as_ref()),
        ]);
        assert_eq!(need, Ok(Some((184, "trellismx_p8_decode".to_owned()))));
        let auto = automatic_stack_limit(&recorded, &need).expect("should lower 1024 -> 192");
        assert_eq!(
            auto,
            AutoStackLimit {
                target: 192,
                max_verified: 184,
                max_symbol: "trellismx_p8_decode".to_owned(),
                recorded: 1024,
            }
        );

        check_stack_limit(256, 0, &need).unwrap();
        check_stack_limit(184, 0, &need).unwrap();
        let error = check_stack_limit(183, 2, &need).unwrap_err().to_string();
        assert!(
            error.contains("184 B") && error.contains("trellismx_p8_decode"),
            "{error}"
        );
    }

    #[test]
    fn parses_bytes_and_rejects_zero_huge_and_text() {
        assert_eq!(parse_stack_limit("256"), Ok(256));
        assert_eq!(parse_stack_limit(" 1024 "), Ok(1024));
        assert_eq!(parse_stack_limit("1048576"), Ok(1 << 20));
        for bad in ["0", "1048577", "-256", "256B", "0x100", "", "2.5"] {
            assert!(parse_stack_limit(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn option_wins_over_environment_and_empty_environment_means_none() {
        assert_eq!(resolve_stack_limit(None, None).unwrap(), None);
        assert_eq!(resolve_stack_limit(None, Some("")).unwrap(), None);
        assert_eq!(resolve_stack_limit(None, Some(" ")).unwrap(), None);
        assert_eq!(resolve_stack_limit(None, Some("256")).unwrap(), Some(256));
        assert_eq!(
            resolve_stack_limit(Some(512), Some("256")).unwrap(),
            Some(512)
        );
        assert_eq!(
            resolve_stack_limit(Some(512), Some("junk")).unwrap(),
            Some(512)
        );
        let error = resolve_stack_limit(None, Some("junk"))
            .unwrap_err()
            .to_string();
        assert!(error.contains(STACK_LIMIT_ENV), "{error}");
        assert!(resolve_stack_limit(Some(0), None).is_err());
    }

    #[test]
    fn automatic_sizing_falls_back_on_recursive_or_unbounded_kernels() {
        let recorded = [[STACK_LIMIT_ID, 1024], [1, 9_240_576]];

        let recursive = kernel_stack_needs(&cubin(
            &["recur"],
            &[(EIATTR_MIN_STACK_SIZE, 1, 32)],
            &[(0, 0xffff_ffff), (1, 1)],
            &[],
        ));
        let need = registered_stack_need([("recur", recursive.as_ref())]);
        assert!(need.is_err());
        assert_eq!(automatic_stack_limit(&recorded, &need), None);
        assert!(check_stack_limit(1 << 20, 0, &need)
            .unwrap_err()
            .to_string()
            .contains("unbounded"));

        let small = kernel_stack_needs(&cubin(
            &["present"],
            &[(EIATTR_MIN_STACK_SIZE, 1, 32)],
            &[],
            &[],
        ));
        let missing = registered_stack_need([("absent", small.as_ref())]);
        assert!(missing.is_err());
        assert_eq!(automatic_stack_limit(&recorded, &missing), None);
        assert!(check_stack_limit(1024, 0, &missing).is_err());

        let malformed = kernel_stack_needs(b"not an elf");
        let unreadable = registered_stack_need([("kernel", malformed.as_ref())]);
        assert!(unreadable.is_err());
        assert_eq!(automatic_stack_limit(&recorded, &unreadable), None);
        assert!(check_stack_limit(1024, 1, &unreadable)
            .unwrap_err()
            .to_string()
            .contains("cannot be bounded"));

        let empty = registered_stack_need(std::iter::empty());
        assert_eq!(empty, Ok(None));
        assert_eq!(automatic_stack_limit(&recorded, &empty), None);

        let bounded = Ok(Some((32, "k".to_owned())));
        assert_eq!(automatic_stack_limit(&[[1, 9_240_576]], &bounded), None);
    }

    #[test]
    fn automatic_sizing_is_noop_when_target_meets_or_exceeds_recorded_limit() {
        let need_184 = Ok(Some((184, "k".to_owned())));
        assert_eq!(
            automatic_stack_limit(&[[STACK_LIMIT_ID, 192]], &need_184),
            None
        );
        assert_eq!(
            automatic_stack_limit(&[[STACK_LIMIT_ID, 128]], &need_184),
            None
        );
        let need_0 = Ok(Some((0, "k".to_owned())));
        assert_eq!(
            automatic_stack_limit(&[[STACK_LIMIT_ID, 32]], &need_0),
            None
        );
        let need_1024 = Ok(Some((1024, "k".to_owned())));
        assert_eq!(
            automatic_stack_limit(&[[STACK_LIMIT_ID, 1024]], &need_1024),
            None
        );
        let need_1500 = Ok(Some((1500, "k".to_owned())));
        assert_eq!(
            automatic_stack_limit(&[[STACK_LIMIT_ID, 1024]], &need_1500),
            None
        );
    }

    #[test]
    fn analyze_core_includes_shared_codec_cubin_and_fails_closed() {
        use super::super::format::{Context, Core, Function, Module};

        let p8_cubin = cubin(
            &["trellismx_p8_decode", "unused_large"],
            &[
                (EIATTR_MIN_STACK_SIZE, 1, 184),
                (EIATTR_MIN_STACK_SIZE, 2, 1024),
            ],
            &[],
            &[],
        );
        let codec_bounded = cubin(
            &["kv_encode", "kv_decode"],
            &[
                (EIATTR_MIN_STACK_SIZE, 1, 256),
                (EIATTR_MIN_STACK_SIZE, 2, 64),
            ],
            &[],
            &[],
        );
        let codec_unbounded = cubin(
            &["kv_encode"],
            &[(EIATTR_FRAME_SIZE, 1, 64)], // frame-only -> unbounded
            &[],
            &[],
        );
        let core = Core {
            resources: HashMap::new(),
            architecture: [12, 0],
            context: Context {
                flags: 0,
                cache: 0,
                limits: vec![[STACK_LIMIT_ID, 1024], [1, 9_240_576]],
            },
            reservations: vec![],
            allocations: vec![],
            modules: vec![
                Module {
                    name: "main_mod".into(),
                    file: "main.cubin".into(),
                    globals: vec![],
                },
                Module {
                    name: "codec_only".into(),
                    file: "codec.cubin".into(),
                    globals: vec![],
                },
            ],
            functions: vec![Function {
                id: 0,
                module: "main_mod".into(),
                symbol: "trellismx_p8_decode".into(),
                parameter_sizes: vec![],
                attributes: vec![],
            }],
            graphs: vec![],
            execution: None,
            events: vec![],
            external_extents: vec![],
            strided_initializers: vec![],
        };

        let images = HashMap::from([("main_mod", p8_cubin.as_slice())]);
        let auto = analyze_core_stack_limit_from_images(&core, &images, None)
            .expect("should lower 1024 -> 192");
        assert_eq!(auto.target, 192);
        assert_eq!(auto.max_verified, 184);
        assert_eq!(auto.max_symbol, "trellismx_p8_decode");

        // When codec kernels share the base context, their verified stack raises the bound.
        let with_codec =
            analyze_core_stack_limit_from_images(&core, &images, Some(&codec_bounded))
                .expect("should lower 1024 -> 256");
        assert_eq!(with_codec.target, 256);
        assert_eq!(with_codec.max_verified, 256);
        assert_eq!(with_codec.max_symbol, "kv_encode");

        // An unbounded shared codec kernel fails closed to None.
        assert_eq!(
            analyze_core_stack_limit_from_images(&core, &images, Some(&codec_unbounded)),
            None
        );

        // Missing loaded module image fails closed to None.
        assert_eq!(
            analyze_core_stack_limit_from_images(&core, &HashMap::new(), None),
            None
        );
    }

    #[test]
    #[ignore = "requires nvcc and nvlink on PATH"]
    fn real_nvcc_and_nvlink_cubins_verify_bounded_and_reject_recursive_kernels() {
        use std::process::Command;

        struct TempDir(std::path::PathBuf);
        impl Drop for TempDir {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }
        let dir = TempDir(std::env::temp_dir().join(format!(
            "flare-stack-limit-test-{}",
            std::process::id()
        )));
        let _ = std::fs::remove_dir_all(&dir.0);
        std::fs::create_dir_all(&dir.0).unwrap();
        let cu = dir.0.join("stack_probe.cu");
        let whole_cubin = dir.0.join("whole.cubin");
        let rdc_obj = dir.0.join("rdc.o");
        let rdc_cubin = dir.0.join("rdc.cubin");
        std::fs::write(
            &cu,
            r#"
__device__ __noinline__ int helper(int x) {
    volatile int buf[16];
    buf[x & 15] = x;
    return buf[(x + 1) & 15] + 1;
}
__device__ __noinline__ int rec(int n, int *sink) {
    volatile int buf[8];
    buf[n & 7] = n;
    if (n <= 0) return buf[0];
    int a = rec(n - 1, sink);
    int b = rec(n - 2, sink);
    *sink = a + b;
    return a + b + buf[(n + 1) & 7];
}
extern "C" __global__ void leaf_zero(int *out) { *out = 1; }
extern "C" __global__ void leaf_local(int *out, int i) {
    volatile int arr[32];
    arr[i & 31] = i;
    *out = arr[(i + 1) & 31];
}
extern "C" __global__ void calls_helper(int *out, int x) {
    volatile int a[4];
    a[x & 3] = x;
    *out = helper(x) + a[(x + 1) & 3];
}
extern "C" __global__ void calls_rec(int *out, int n) { *out = rec(n, out); }
"#,
        )
        .unwrap();

        let status = Command::new("nvcc")
            .args([
                "-cubin",
                "-O3",
                "-arch=sm_120",
                cu.to_str().unwrap(),
                "-o",
                whole_cubin.to_str().unwrap(),
            ])
            .status()
            .expect("nvcc invocation failed");
        assert!(status.success(), "nvcc -cubin failed");

        let whole_needs = kernel_stack_needs(&std::fs::read(&whole_cubin).unwrap()).unwrap();
        assert_eq!(whole_needs["leaf_zero"], Some(0));
        assert!(
            whole_needs["leaf_local"].unwrap() >= 128,
            "leaf_local stack should cover its 128 B array: {:?}",
            whole_needs["leaf_local"]
        );
        assert!(
            whole_needs["calls_helper"].unwrap() >= 64,
            "calls_helper stack should cover callee frame: {:?}",
            whole_needs["calls_helper"]
        );

        let status = Command::new("nvcc")
            .args([
                "-rdc=true",
                "-dc",
                "-O3",
                "-arch=sm_120",
                cu.to_str().unwrap(),
                "-o",
                rdc_obj.to_str().unwrap(),
            ])
            .status()
            .expect("nvcc -rdc failed");
        assert!(status.success(), "nvcc -rdc -dc failed");
        let status = Command::new("nvlink")
            .args([
                "-arch=sm_120",
                rdc_obj.to_str().unwrap(),
                "-o",
                rdc_cubin.to_str().unwrap(),
            ])
            .status()
            .expect("nvlink failed");
        assert!(status.success(), "nvlink failed");

        // Linked RDC cubin carries SHT_CUDA_PROTOTYPE + recursion cycle + 0xffffffff sentinel:
        // every kernel in the module fails closed to None.
        let rdc_needs = kernel_stack_needs(&std::fs::read(&rdc_cubin).unwrap()).unwrap();
        assert_eq!(rdc_needs["calls_rec"], None);
    }
}
