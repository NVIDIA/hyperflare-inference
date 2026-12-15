/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! ELF transformations that preserve CUDA section and symbol indices.

use super::{ExportResult, Kernel, invalid, wire};
use libloading::Library;
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::ffi::{CString, OsStr, c_char, c_int, c_uint, c_void};
use std::path::{Path, PathBuf};
use std::sync::Arc;

const EM_CUDA: u64 = 190;
const PT_LOAD: u32 = 1;
const PT_PHDR: u32 = 6;
const SHT_SYMTAB: u32 = 2;
const SHT_STRTAB: u32 = 3;
const SHT_RELA: u32 = 4;
#[cfg(test)]
const SHT_PROGBITS: u32 = 1;
const SHT_NOBITS: u32 = 8;
const SHT_REL: u32 = 9;
const SHT_CUDA_INFO: u32 = 0x7000_0000;
const SHT_CUDA_CALLGRAPH: u32 = 0x7000_0001;
const SHT_CUDA_PROTOTYPE: u32 = 0x7000_0002;
const SHT_CUDA_MERC_START: u32 = 0x7000_0080;
const SHT_CUDA_MERC_SYMTAB: u32 = 0x7000_0085;
const SHT_CUDA_MERC_END: u32 = 0x7000_00ff;
const SHF_WRITE: u64 = 0x1;
const SHF_ALLOC: u64 = 0x2;
const SHF_INFO_LINK: u64 = 0x40;
const SHF_CUDA_MERCURY: u64 = 0x1000_0000;
const SHN_LORESERVE: u16 = 0xff00;
const SHN_XINDEX: u16 = 0xffff;
const MAX_SECTION_ALIGN: u64 = 65536;

#[derive(Clone, Debug)]
struct Section {
    name: usize,
    kind: u32,
    flags: u64,
    addr: u64,
    offset: usize,
    size: usize,
    link: usize,
    info: u32,
    align: u64,
    stride: usize,
}
struct Elf<'a> {
    image: &'a [u8],
    offset: usize,
    names: usize,
    sections: Vec<Section>,
}
fn number(image: &[u8], offset: usize, size: usize) -> ExportResult<u64> {
    let bytes = image
        .get(
            offset
                ..offset
                    .checked_add(size)
                    .ok_or_else(|| invalid("invalid cubin extent"))?,
        )
        .ok_or_else(|| invalid("invalid cubin extent"))?;
    let mut value = [0; 8];
    value[..size].copy_from_slice(bytes);
    Ok(u64::from_le_bytes(value))
}
fn put(image: &mut [u8], offset: usize, value: u64, size: usize) {
    image[offset..offset + size].copy_from_slice(&value.to_le_bytes()[..size]);
}
fn overlap(a: usize, size: usize, b: usize, length: usize) -> bool {
    size > 0
        && length > 0
        && (a as u128) < b as u128 + length as u128
        && (b as u128) < a as u128 + size as u128
}
impl<'a> Elf<'a> {
    fn parse(image: &'a [u8]) -> ExportResult<Self> {
        if image.len() < 64 || &image[..6] != b"\x7fELF\x02\x01" {
            return Err(invalid("expected an ELF64 little-endian cubin"));
        }
        let offset = number(image, 40, 8)? as usize;
        let count = number(image, 60, 2)? as usize;
        let names = number(image, 62, 2)? as usize;
        if number(image, 58, 2)? != 64
            || names == 0
            || names >= count
            || offset
                .checked_add(count * 64)
                .is_none_or(|end| end > image.len())
        {
            return Err(invalid("invalid cubin ELF section table"));
        }
        let mut sections = Vec::with_capacity(count);
        for i in 0..count {
            let p = offset + i * 64;
            sections.push(Section {
                name: number(image, p, 4)? as usize,
                kind: number(image, p + 4, 4)? as u32,
                flags: number(image, p + 8, 8)?,
                addr: number(image, p + 16, 8)?,
                offset: number(image, p + 24, 8)? as usize,
                size: number(image, p + 32, 8)? as usize,
                link: number(image, p + 40, 4)? as usize,
                info: number(image, p + 44, 4)? as u32,
                align: number(image, p + 48, 8)?,
                stride: number(image, p + 56, 8)? as usize,
            });
        }
        Ok(Self {
            image,
            offset,
            names,
            sections,
        })
    }
    fn contents(&self, index: usize) -> ExportResult<&'a [u8]> {
        let s = self
            .sections
            .get(index)
            .ok_or_else(|| invalid("invalid cubin section reference"))?;
        if s.kind == SHT_NOBITS {
            return Err(invalid("invalid cubin section extent"));
        }
        self.image
            .get(
                s.offset
                    ..s.offset
                        .checked_add(s.size)
                        .ok_or_else(|| invalid("invalid cubin section extent"))?,
            )
            .ok_or_else(|| invalid("invalid cubin section extent"))
    }
    fn string(&self, table: usize, index: usize) -> ExportResult<&'a [u8]> {
        if self.sections.get(table).is_none_or(|s| s.kind != SHT_STRTAB) {
            return Err(invalid("invalid cubin string reference"));
        }
        let data = self
            .contents(table)?
            .get(index..)
            .ok_or_else(|| invalid("invalid cubin string reference"))?;
        let end = data
            .iter()
            .position(|b| *b == 0)
            .ok_or_else(|| invalid("unterminated cubin string"))?;
        Ok(&data[..end])
    }
    fn symbols(
        &self,
        alternate: bool,
    ) -> ExportResult<Vec<(usize, usize, &'a [u8], u8, usize, u64, usize)>> {
        let mut result = Vec::new();
        for (index, s) in self.sections.iter().enumerate() {
            if s.kind != SHT_SYMTAB && !(alternate && s.kind == SHT_CUDA_MERC_SYMTAB) {
                continue;
            }
            if s.link == 0 || s.link >= self.sections.len() || s.stride != 24 || s.size % 24 != 0 {
                return Err(invalid("invalid cubin symbol table"));
            }
            self.contents(index)
                .map_err(|_| invalid("invalid cubin symbol table extent"))?;
            for p in (s.offset..s.offset + s.size).step_by(24) {
                result.push((
                    p,
                    s.link,
                    self.string(s.link, number(self.image, p, 4)? as usize)?,
                    self.image[p + 4] & 15,
                    number(self.image, p + 6, 2)? as usize,
                    number(self.image, p + 8, 8)?,
                    number(self.image, p + 16, 8)? as usize,
                ));
            }
        }
        Ok(result)
    }
}

pub(crate) fn strip_global_source(symbol: &str, data: &[u8]) -> ExportResult<Vec<u8>> {
    if !symbol.starts_with("assertFile_") {
        return Ok(data.to_vec());
    }
    if data.last() != Some(&0) {
        return Err(invalid(
            "CUDA assertion filename must be a terminated string",
        ));
    }
    let mut result = vec![0; data.len()];
    let length = 6.min(data.len() - 1);
    result[..length].copy_from_slice(&b"kernel"[..length]);
    Ok(result)
}

pub(crate) fn strip_debug(image: &[u8]) -> ExportResult<Vec<u8>> {
    let elf = Elf::parse(image)?;
    let mut debug = BTreeSet::new();
    for (i, s) in elf.sections.iter().enumerate() {
        let name = elf.string(elf.names, s.name)?;
        if is_debug_section(name) {
            debug.insert(i);
        }
    }
    let mut result = image.to_vec();
    for &i in &debug {
        let s = &elf.sections[i];
        if (s.flags & SHF_ALLOC) != 0
            || s.offset
                .checked_add(s.size)
                .is_none_or(|end| end > image.len())
        {
            return Err(invalid("invalid or device-allocated cubin debug section"));
        }
        for (j, t) in elf.sections.iter().enumerate() {
            if !debug.contains(&j)
                && t.kind != SHT_NOBITS
                && overlap(s.offset, s.size, t.offset, t.size)
            {
                return Err(invalid("cubin debug section overlaps executable metadata"));
            }
        }
        result[s.offset..s.offset + s.size].fill(0);
        put(&mut result, elf.offset + i * 64 + 32, 0, 8);
    }
    for (_, _, name, kind, index, value, size) in elf.symbols(true)? {
        if kind != 1
            || !name.starts_with(b"assertFile_")
            || index == 0
            || index >= elf.sections.len()
        {
            continue;
        }
        let s = &elf.sections[index];
        if s.kind == SHT_NOBITS
            || value
                .checked_add(size as u64)
                .is_none_or(|end| end > s.size as u64)
        {
            return Err(invalid("invalid CUDA assertion filename symbol"));
        }
        elf.contents(index)?;
        let start = s.offset + value as usize;
        let clean = strip_global_source(std::str::from_utf8(name)?, &image[start..start + size])?;
        result[start..start + size].copy_from_slice(&clean);
    }
    Ok(result)
}

pub(crate) fn global_symbols(image: &[u8]) -> ExportResult<Vec<String>> {
    Elf::parse(image)?.global_symbols_inner()
}

/// Returns true if the cubin carries any module-level state section (`.nv.global*`,
/// `.nv.texref*`, `.nv.surfref*`, `.nv.samplerref*`, non-parameter `.nv.constant*`,
/// `.bss*`, `.data*`, or their SM120+ `.nv.merc*`/`.nv.capmerc*` counterparts) or any
/// `STT_OBJECT` symbol referencing such a section across standard and `SHT_CUDA_MERC_SYMTAB`
/// symbol tables.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn has_module_state_sections(image: &[u8]) -> ExportResult<bool> {
    Elf::parse(image)?.has_module_state_sections_inner()
}

/// Inspects both `global_symbols` and `has_module_state_sections` from a single `Elf::parse`.
pub(crate) fn inspect_module_state(image: &[u8]) -> ExportResult<(Vec<String>, bool)> {
    let elf = Elf::parse(image)?;
    Ok((
        elf.global_symbols_inner()?,
        elf.has_module_state_sections_inner()?,
    ))
}

/// Returns true if an ELF section name represents module-level state rather than per-kernel
/// parameter space (`.nv.constant0.<func>`), code, debug, info, or relocation metadata.
///
/// Normalizes SM120+ Mercury/capmerc prefixes (`.nv.merc*`, `.nv.capmerc*`) so stateless
/// Mercury cubins remain deduplicatable while Mercury-prefixed state sections (such as
/// `.nv.merc.nv.global*` or `.nv.merc.nv.constant*`) are treated as stateful.
fn is_module_state_section_name(name: &[u8]) -> bool {
    let base = name
        .strip_prefix(b".nv.merc")
        .or_else(|| name.strip_prefix(b".nv.capmerc"))
        .unwrap_or(name);
    let stem = base.strip_prefix(b".nv").unwrap_or(base);
    stem.starts_with(b".global")
        || stem.starts_with(b".texref")
        || stem.starts_with(b".surfref")
        || stem.starts_with(b".samplerref")
        || (stem.starts_with(b".constant") && !stem.starts_with(b".constant0."))
        || stem == b".bss"
        || stem.starts_with(b".bss.")
        || stem == b".data"
        || stem.starts_with(b".data.")
}

impl<'a> Elf<'a> {
    fn global_symbols_inner(&self) -> ExportResult<Vec<String>> {
        let mut result = BTreeSet::new();
        for (_, _, name, kind, index, _, size) in self.symbols(false)? {
            if kind != 1 || size == 0 || index == 0 || index >= self.sections.len() {
                continue;
            }
            let section_name = self.string(self.names, self.sections[index].name)?;
            if section_name.starts_with(b".nv.global") || section_name.starts_with(b".nv.constant")
            {
                result.insert(std::str::from_utf8(name)?.to_owned());
            }
        }
        Ok(result.into_iter().collect())
    }

    fn has_module_state_sections_inner(&self) -> ExportResult<bool> {
        for s in &self.sections {
            if s.size == 0 {
                continue;
            }
            let name = self.string(self.names, s.name)?;
            if is_module_state_section_name(name) {
                return Ok(true);
            }
        }
        for (_, _, _, kind, index, _, size) in self.symbols(true)? {
            if kind != 1 || size == 0 || index == 0 || index >= self.sections.len() {
                continue;
            }
            let section_name = self.string(self.names, self.sections[index].name)?;
            if is_module_state_section_name(section_name) {
                return Ok(true);
            }
        }
        Ok(false)
    }
}

fn is_debug_section(name: &[u8]) -> bool {
    // Relocations and Mercury can wrap a section name. After the section kind,
    // a suffix such as `debug_tiles` in `.text.debug_tiles` names the kernel.
    let Some(section) = name.strip_prefix(b".") else {
        return false;
    };
    let kind = section
        .split(|&byte| byte == b'.')
        .find(|part| !matches!(*part, b"rel" | b"rela" | b"nv" | b"merc" | b"capmerc"));
    name == b".comment"
        || kind.is_some_and(|kind| {
            kind.starts_with(b"debug")
                || kind.starts_with(b"zdebug")
                || kind.starts_with(b"nv_debug")
        })
}

fn is_mercury_section(section: &Section, name: &[u8]) -> bool {
    (SHT_CUDA_MERC_START..=SHT_CUDA_MERC_END).contains(&section.kind)
        || (section.flags & SHF_CUDA_MERCURY) != 0
        || name.starts_with(b".nv.merc")
        || name.starts_with(b".nv.capmerc")
}

fn sh_info_is_section(section: &Section, name: &[u8]) -> bool {
    if section.kind == SHT_SYMTAB || name.starts_with(b".text.") {
        return false;
    }
    if section.kind == SHT_REL
        || section.kind == SHT_RELA
        || (section.flags & SHF_INFO_LINK) != 0
        || name.starts_with(b".nv.info.")
        || name.starts_with(b".nv.shared.")
        || name.starts_with(b".nv.local.")
    {
        return true;
    }
    // Per-kernel constant banks (e.g. .nv.constant0.<fn>, .nv.constant2.<fn>) carry
    // the target .text.<fn> section index in sh_info even when SHF_INFO_LINK is omitted.
    if let Some(rest) = name.strip_prefix(b".nv.constant") {
        return rest.contains(&b'.');
    }
    false
}

fn pad_to(out: &mut Vec<u8>, align: usize) {
    let target = out.len().next_multiple_of(align.max(1));
    if target > out.len() {
        out.resize(target, 0);
    }
}

struct EiattrRecord<'a> {
    fmt: u8,
    attr: u8,
    raw: &'a [u8],
}

fn parse_eiattr_records(raw: &[u8]) -> Option<Vec<EiattrRecord<'_>>> {
    let mut records = Vec::new();
    let mut o = 0usize;
    while o < raw.len() {
        if o + 4 > raw.len() {
            return None;
        }
        let fmt = raw[o];
        let attr = raw[o + 1];
        let rec_len = match fmt {
            1 | 2 | 3 => 4,
            4 => 4 + u16::from_le_bytes([raw[o + 2], raw[o + 3]]) as usize,
            _ => return None,
        };
        if o + rec_len > raw.len() {
            return None;
        }
        records.push(EiattrRecord {
            fmt,
            attr,
            raw: &raw[o..o + rec_len],
        });
        o += rec_len;
    }
    Some(records)
}

fn filter_global_nvinfo(raw: &[u8], dead_syms: &BTreeSet<usize>) -> Option<Vec<u8>> {
    let records = parse_eiattr_records(raw)?;
    let mut out = Vec::with_capacity(raw.len());
    for rec in records {
        // Global .nv.info carries per-symbol EIATTR_FRAME_SIZE (0x11),
        // EIATTR_MIN_STACK_SIZE (0x12), EIATTR_MAX_STACK_SIZE (0x23), and
        // EIATTR_REGCOUNT (0x2f) as (u32 sym_idx, u32 val).
        if rec.fmt == 4
            && rec.raw.len() == 12
            && matches!(rec.attr, 0x11 | 0x12 | 0x23 | 0x2f)
        {
            let sym_idx =
                u32::from_le_bytes([rec.raw[4], rec.raw[5], rec.raw[6], rec.raw[7]]) as usize;
            if dead_syms.contains(&sym_idx) {
                continue;
            }
        }
        out.extend_from_slice(rec.raw);
    }
    Some(out)
}

fn is_direct_callgraph_sentinel(a: u32, b: u32) -> bool {
    a == 0 && b == 0xffff_ffff
}

fn filter_callgraph(raw: &[u8], dead_syms: &BTreeSet<usize>) -> Option<Vec<u8>> {
    if raw.len() % 8 != 0 {
        return None;
    }
    let mut out = Vec::with_capacity(raw.len());
    for chunk in raw.chunks_exact(8) {
        let a = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        let b = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
        if is_direct_callgraph_sentinel(a, b) {
            out.extend_from_slice(chunk);
            continue;
        }
        // Any other sentinel (including 0xffff_fffe CG_PROTO and 0xffff_fffd CG_ICALL)
        // introduces subsections whose payloads hold .strtab byte offsets rather than
        // symbol indices; fall back to passthrough instead of corrupting offsets.
        if a == 0 || b >= 0xffff_fff0 {
            return None;
        }
        if dead_syms.contains(&(a as usize)) || dead_syms.contains(&(b as usize)) {
            continue;
        }
        out.extend_from_slice(chunk);
    }
    Some(out)
}

struct Sym<'a> {
    info: u8,
    other: u8,
    shndx: u16,
    value: u64,
    size: u64,
    name: &'a [u8],
}

struct PrunableLayout<'a> {
    sec_names: Vec<&'a [u8]>,
    symtab_idx: usize,
    strtab_idx: usize,
    syms: Vec<Sym<'a>>,
    keep_text: BTreeSet<usize>,
}

fn callee_text_section(syms: &[Sym<'_>], sec_names: &[&[u8]], sym_idx: usize) -> Option<usize> {
    let sym = syms.get(sym_idx)?;
    let shx = sym.shndx as usize;
    (shx > 0 && shx < sec_names.len() && sec_names[shx].starts_with(b".text.")).then_some(shx)
}

fn parse_prunable_layout<'a>(
    elf: &'a Elf<'a>,
    keep_functions: &BTreeSet<&str>,
) -> ExportResult<Option<PrunableLayout<'a>>> {
    let image = elf.image;
    let machine = number(image, 18, 2)?;
    let phoff = number(image, 32, 8)? as usize;
    let phentsize = number(image, 54, 2)? as usize;
    let phnum = number(image, 56, 2)? as usize;
    if machine != EM_CUDA
        || phnum == 0
        || phentsize != 56
        || elf.sections.len() >= SHN_LORESERVE as usize
        || phoff
            .checked_add(phnum * phentsize)
            .is_none_or(|end| end > image.len())
    {
        return Ok(None);
    }

    // Verify standard NVIDIA segment invariants (vaddr == paddr == 0, RX/RW PT_LOAD + PT_PHDR).
    for pi in 0..phnum {
        let p = phoff + pi * phentsize;
        let p_type = number(image, p, 4)? as u32;
        let p_flags = number(image, p + 4, 4)? as u32;
        let p_vaddr = number(image, p + 16, 8)?;
        let p_paddr = number(image, p + 24, 8)?;
        if p_vaddr != 0 || p_paddr != 0 {
            return Ok(None);
        }
        match p_type {
            PT_PHDR => {}
            PT_LOAD if p_flags == 5 || p_flags == 6 => {}
            _ => return Ok(None),
        }
    }

    let mut sec_names: Vec<&[u8]> = Vec::with_capacity(elf.sections.len());
    let mut text_by_fn: BTreeMap<&str, usize> = BTreeMap::new();
    let mut symtab_idx: Option<usize> = None;
    for (si, s) in elf.sections.iter().enumerate() {
        if s.addr != 0 || (s.align != 0 && (!s.align.is_power_of_two() || s.align > MAX_SECTION_ALIGN)) {
            return Ok(None);
        }
        let name = elf.string(elf.names, s.name)?;
        if si > 0 && name.is_empty() {
            return Ok(None);
        }
        // Mercury sections (including .nv.merc.symtab) and .nv.prototype carry their own
        // section indices or .strtab offsets that pruning does not rewrite.
        if is_mercury_section(s, name) || s.kind == SHT_CUDA_PROTOTYPE || name == b".nv.prototype" {
            return Ok(None);
        }
        sec_names.push(name);
        if let Some(rest) = name.strip_prefix(b".text.") {
            let Ok(fn_name) = std::str::from_utf8(rest) else {
                return Ok(None);
            };
            text_by_fn.insert(fn_name, si);
        } else if s.kind == SHT_SYMTAB {
            if symtab_idx.is_some() {
                return Ok(None);
            }
            symtab_idx = Some(si);
        }
    }

    if text_by_fn.len() <= keep_functions.len() {
        return Ok(None);
    }
    let Some(symtab_idx) = symtab_idx else {
        return Ok(None);
    };
    let symtab_sec = &elf.sections[symtab_idx];
    let strtab_idx = symtab_sec.link;
    if strtab_idx == 0
        || strtab_idx >= elf.sections.len()
        || elf.sections[strtab_idx].kind != SHT_STRTAB
        || symtab_sec.stride != 24
        || symtab_sec.size % 24 != 0
    {
        return Ok(None);
    }

    // Compacting .strtab shifts string offsets; bail if any other non-debug section links to it.
    for (si, s) in elf.sections.iter().enumerate() {
        if si != symtab_idx && s.link == strtab_idx && !is_debug_section(sec_names[si]) {
            return Ok(None);
        }
    }

    let mut keep_text: BTreeSet<usize> = BTreeSet::new();
    for &fn_name in keep_functions {
        let Some(&si) = text_by_fn.get(fn_name) else {
            return Ok(None);
        };
        keep_text.insert(si);
    }

    // Parse all .symtab entries while preserving their original indices.
    let sym_bytes = elf.contents(symtab_idx)?;
    let mut syms: Vec<Sym<'_>> = Vec::with_capacity(sym_bytes.len() / 24);
    for chunk in sym_bytes.chunks_exact(24) {
        let st_name = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) as usize;
        let st_info = chunk[4];
        let st_other = chunk[5];
        let st_shndx = u16::from_le_bytes([chunk[6], chunk[7]]);
        if st_shndx == SHN_XINDEX {
            return Ok(None);
        }
        let st_value = u64::from_le_bytes(chunk[8..16].try_into().unwrap());
        let st_size = u64::from_le_bytes(chunk[16..24].try_into().unwrap());
        let name = elf.string(strtab_idx, st_name)?;
        syms.push(Sym {
            info: st_info,
            other: st_other,
            shndx: st_shndx,
            value: st_value,
            size: st_size,
            name,
        });
    }

    Ok(Some(PrunableLayout {
        sec_names,
        symtab_idx,
        strtab_idx,
        syms,
        keep_text,
    }))
}

fn compute_reachable_text(
    elf: &Elf<'_>,
    layout: &PrunableLayout<'_>,
) -> ExportResult<Option<BTreeSet<usize>>> {
    let mut keep_text = layout.keep_text.clone();
    let sec_names = &layout.sec_names;
    let syms = &layout.syms;

    // Retain any .text.* section referenced by non-debug relocation tables (e.g. .rel.nv.constant4).
    for (si, s) in elf.sections.iter().enumerate() {
        if s.kind != SHT_REL && s.kind != SHT_RELA {
            continue;
        }
        let target = s.info as usize;
        if target < sec_names.len() && is_debug_section(sec_names[target]) {
            continue;
        }
        if is_debug_section(sec_names[si]) {
            continue;
        }
        let stride = if s.kind == SHT_REL { 16 } else { 24 };
        let rel_bytes = elf.contents(si)?;
        if rel_bytes.len() % stride != 0 {
            return Ok(None);
        }
        for chunk in rel_bytes.chunks_exact(stride) {
            let r_info = u64::from_le_bytes(chunk[8..16].try_into().unwrap());
            let r_sym = (r_info >> 32) as usize;
            if let Some(shx) = callee_text_section(syms, sec_names, r_sym) {
                keep_text.insert(shx);
            }
        }
    }

    // Build direct-call edges from .nv.callgraph; bail if prototype/icall subsections appear.
    let mut cg_edges: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (si, s) in elf.sections.iter().enumerate() {
        if s.kind != SHT_CUDA_CALLGRAPH {
            continue;
        }
        let raw = elf.contents(si)?;
        if raw.len() % 8 != 0 {
            return Ok(None);
        }
        for chunk in raw.chunks_exact(8) {
            let a = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            let b = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
            if is_direct_callgraph_sentinel(a, b) {
                continue;
            }
            if a == 0 || b >= 0xffff_fff0 {
                return Ok(None);
            }
            let (a, b) = (a as usize, b as usize);
            if a >= syms.len() || b >= syms.len() {
                return Ok(None);
            }
            cg_edges.entry(a).or_default().push(b);
        }
    }

    // Map .text.<fn> section index -> its .nv.info.<fn> section index (for EIATTR_EXTERNS).
    let mut info_for_text: BTreeMap<usize, usize> = BTreeMap::new();
    for (si, s) in elf.sections.iter().enumerate() {
        if s.kind == SHT_CUDA_INFO && sec_names[si].starts_with(b".nv.info.") {
            let target = s.info as usize;
            if target > 0 && target < sec_names.len() {
                info_for_text.insert(target, si);
            }
        }
    }

    // Transitive closure over .nv.callgraph and per-function EIATTR_EXTERNS (0x0f).
    loop {
        let mut added = false;
        let mut new_secs = Vec::new();
        for (sym_idx, sym) in syms.iter().enumerate() {
            if !keep_text.contains(&(sym.shndx as usize)) {
                continue;
            }
            if let Some(callees) = cg_edges.get(&sym_idx) {
                for &callee in callees {
                    if let Some(shx) = callee_text_section(syms, sec_names, callee) {
                        new_secs.push(shx);
                    }
                }
            }
        }
        for &text_si in &keep_text {
            let Some(&info_si) = info_for_text.get(&text_si) else {
                continue;
            };
            let Some(records) = parse_eiattr_records(elf.contents(info_si)?) else {
                return Ok(None);
            };
            for rec in records {
                if rec.fmt == 4 && rec.attr == 0x0f {
                    let payload = &rec.raw[4..];
                    if payload.len() % 4 != 0 {
                        return Ok(None);
                    }
                    for chunk in payload.chunks_exact(4) {
                        let ext_sym =
                            u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) as usize;
                        if let Some(shx) = callee_text_section(syms, sec_names, ext_sym) {
                            new_secs.push(shx);
                        }
                    }
                }
            }
        }
        for shx in new_secs {
            if keep_text.insert(shx) {
                added = true;
            }
        }
        if !added {
            break;
        }
    }

    Ok(Some(keep_text))
}

fn emit_pruned_cubin(
    elf: &Elf<'_>,
    layout: &PrunableLayout<'_>,
    keep_text: &BTreeSet<usize>,
) -> ExportResult<Option<Vec<u8>>> {
    let sec_names = &layout.sec_names;
    let symtab_idx = layout.symtab_idx;
    let strtab_idx = layout.strtab_idx;
    let syms = &layout.syms;

    // Drop dead .text.* sections, debug sections, and any section whose sh_info targets a dropped section.
    let mut keep_sec = vec![true; elf.sections.len()];
    for (si, name) in sec_names.iter().enumerate().skip(1) {
        if is_debug_section(name) {
            keep_sec[si] = false;
        } else if name.starts_with(b".text.") && !keep_text.contains(&si) {
            keep_sec[si] = false;
        }
    }
    loop {
        let mut changed = false;
        for (si, s) in elf.sections.iter().enumerate().skip(1) {
            if !keep_sec[si] {
                continue;
            }
            if sh_info_is_section(s, sec_names[si]) {
                let target = s.info as usize;
                if target > 0 && target < keep_sec.len() && !keep_sec[target] {
                    keep_sec[si] = false;
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }

    if !keep_sec[symtab_idx]
        || !keep_sec[strtab_idx]
        || !keep_sec[elf.names]
        || keep_sec.iter().all(|&k| k)
    {
        return Ok(None);
    }

    let mut old_to_new_sec: Vec<Option<usize>> = vec![None; elf.sections.len()];
    let mut new_secs_old_idx: Vec<usize> = Vec::new();
    for (si, &keep) in keep_sec.iter().enumerate() {
        if keep {
            old_to_new_sec[si] = Some(new_secs_old_idx.len());
            new_secs_old_idx.push(si);
        }
    }

    // Rebuild .shstrtab with surviving section names.
    let mut shstr_buf = vec![0u8];
    let mut new_sec_name_off = vec![0u32; elf.sections.len()];
    for &old_si in &new_secs_old_idx {
        let name = sec_names[old_si];
        if !name.is_empty() {
            new_sec_name_off[old_si] = shstr_buf.len() as u32;
            shstr_buf.extend_from_slice(name);
            shstr_buf.push(0);
        }
    }

    // Rebuild .symtab (keeping exact symbol indices) and compact .strtab.
    let mut str_buf = vec![0u8];
    let mut str_cache: BTreeMap<&[u8], u32> = BTreeMap::new();
    str_cache.insert(b"", 0);
    fn add_str<'a>(
        str_buf: &mut Vec<u8>,
        str_cache: &mut BTreeMap<&'a [u8], u32>,
        name: &'a [u8],
    ) -> u32 {
        if let Some(&off) = str_cache.get(name) {
            return off;
        }
        let off = str_buf.len() as u32;
        str_buf.extend_from_slice(name);
        str_buf.push(0);
        str_cache.insert(name, off);
        off
    }

    let mut dead_syms: BTreeSet<usize> = BTreeSet::new();
    let mut new_symtab = Vec::with_capacity(syms.len() * 24);
    for (idx, sym) in syms.iter().enumerate() {
        let mut entry = [0u8; 24];
        if idx == 0 {
            new_symtab.extend_from_slice(&entry);
            continue;
        }
        if sym.shndx == 0 || sym.shndx >= SHN_LORESERVE {
            let n_off = add_str(&mut str_buf, &mut str_cache, sym.name);
            put(&mut entry, 0, n_off as u64, 4);
            entry[4] = sym.info;
            entry[5] = sym.other;
            put(&mut entry, 6, sym.shndx as u64, 2);
            put(&mut entry, 8, sym.value, 8);
            put(&mut entry, 16, sym.size, 8);
        } else if let Some(new_shx) = old_to_new_sec.get(sym.shndx as usize).copied().flatten() {
            let n_off = add_str(&mut str_buf, &mut str_cache, sym.name);
            put(&mut entry, 0, n_off as u64, 4);
            entry[4] = sym.info;
            entry[5] = sym.other;
            put(&mut entry, 6, new_shx as u64, 2);
            put(&mut entry, 8, sym.value, 8);
            put(&mut entry, 16, sym.size, 8);
        } else {
            // Preserve local/global binding so symtab.sh_info stays valid; clear type, section, and name.
            dead_syms.insert(idx);
            entry[4] = sym.info & 0xf0;
        }
        new_symtab.extend_from_slice(&entry);
    }

    // Prepare payloads for surviving sections.
    let mut payloads: BTreeMap<usize, Vec<u8>> = BTreeMap::new();
    for &old_si in &new_secs_old_idx {
        let s = &elf.sections[old_si];
        if old_si == 0 || s.kind == SHT_NOBITS {
            continue;
        }
        if old_si == elf.names {
            payloads.insert(old_si, std::mem::take(&mut shstr_buf));
        } else if old_si == strtab_idx {
            payloads.insert(old_si, std::mem::take(&mut str_buf));
        } else if old_si == symtab_idx {
            payloads.insert(old_si, std::mem::take(&mut new_symtab));
        } else if s.kind == SHT_CUDA_INFO && sec_names[old_si] == b".nv.info" {
            let Some(filtered) = filter_global_nvinfo(elf.contents(old_si)?, &dead_syms) else {
                return Ok(None);
            };
            payloads.insert(old_si, filtered);
        } else if s.kind == SHT_CUDA_CALLGRAPH {
            let Some(filtered) = filter_callgraph(elf.contents(old_si)?, &dead_syms) else {
                return Ok(None);
            };
            payloads.insert(old_si, filtered);
        }
    }

    // Partition surviving sections into non-ALLOC, RX PT_LOAD, and RW PT_LOAD.
    let mut non_alloc = Vec::new();
    let mut rx_alloc = Vec::new();
    let mut rw_alloc = Vec::new();
    for &old_si in &new_secs_old_idx {
        if old_si == 0 {
            continue;
        }
        let s = &elf.sections[old_si];
        if (s.flags & SHF_ALLOC) == 0 {
            non_alloc.push(old_si);
        } else if (s.flags & SHF_WRITE) != 0 {
            rw_alloc.push(old_si);
        } else {
            if s.kind == SHT_NOBITS {
                return Ok(None);
            }
            rx_alloc.push(old_si);
        }
    }

    let mut out = vec![0u8; 64];
    let mut new_offsets = vec![0usize; elf.sections.len()];
    let mut new_sizes = vec![0usize; elf.sections.len()];

    let place = |old_si: usize,
                 out: &mut Vec<u8>,
                 new_offsets: &mut [usize],
                 new_sizes: &mut [usize]|
     -> ExportResult<()> {
        let s = &elf.sections[old_si];
        let align = s.align.max(1) as usize;
        if s.kind == SHT_NOBITS {
            new_offsets[old_si] = out.len().next_multiple_of(align);
            new_sizes[old_si] = s.size;
            return Ok(());
        }
        pad_to(out, align);
        new_offsets[old_si] = out.len();
        if let Some(owned) = payloads.get(&old_si) {
            new_sizes[old_si] = owned.len();
            out.extend_from_slice(owned);
        } else {
            let slice = elf.contents(old_si)?;
            new_sizes[old_si] = slice.len();
            out.extend_from_slice(slice);
        }
        Ok(())
    };

    for &old_si in &non_alloc {
        place(old_si, &mut out, &mut new_offsets, &mut new_sizes)?;
    }

    let rx_align = rx_alloc
        .iter()
        .map(|&si| elf.sections[si].align.max(1) as usize)
        .max()
        .unwrap_or(8)
        .max(8);
    pad_to(&mut out, rx_align);
    let rx_start = out.len();
    for &old_si in &rx_alloc {
        place(old_si, &mut out, &mut new_offsets, &mut new_sizes)?;
    }
    let rx_end = out.len();

    let has_rw = !rw_alloc.is_empty();
    let mut rw_start = 0usize;
    let mut rw_filesz = 0usize;
    let mut rw_memsz = 0usize;
    let mut rw_align = 8usize;
    if has_rw {
        rw_align = rw_alloc
            .iter()
            .map(|&si| elf.sections[si].align.max(1) as usize)
            .max()
            .unwrap_or(8)
            .max(8);
        pad_to(&mut out, rw_align);
        rw_start = out.len();
        for &old_si in &rw_alloc {
            if elf.sections[old_si].kind != SHT_NOBITS {
                place(old_si, &mut out, &mut new_offsets, &mut new_sizes)?;
            }
        }
        rw_filesz = out.len() - rw_start;
        let mut mem_cur = out.len();
        for &old_si in &rw_alloc {
            let s = &elf.sections[old_si];
            if s.kind == SHT_NOBITS {
                mem_cur = mem_cur.next_multiple_of(s.align.max(1) as usize);
                new_offsets[old_si] = mem_cur;
                new_sizes[old_si] = s.size;
                mem_cur += s.size;
            }
        }
        rw_memsz = mem_cur - rw_start;
    }

    // Section header table.
    pad_to(&mut out, 8);
    let new_shoff = out.len();
    for &old_si in &new_secs_old_idx {
        let mut sh = [0u8; 64];
        if old_si != 0 {
            let s = &elf.sections[old_si];
            let sh_link = if s.link == 0 {
                0
            } else {
                let Some(mapped) = old_to_new_sec.get(s.link).copied().flatten() else {
                    return Ok(None);
                };
                mapped as u32
            };
            let sh_info = if sh_info_is_section(s, sec_names[old_si]) {
                if s.info == 0 {
                    0
                } else {
                    let Some(mapped) = old_to_new_sec.get(s.info as usize).copied().flatten() else {
                        return Ok(None);
                    };
                    mapped as u32
                }
            } else if s.kind == SHT_SYMTAB || sec_names[old_si].starts_with(b".text.") {
                s.info
            } else if s.info != 0 {
                // Bail on unrecognized non-zero sh_info rather than emitting a stale index.
                return Ok(None);
            } else {
                0
            };
            put(&mut sh, 0, new_sec_name_off[old_si] as u64, 4);
            put(&mut sh, 4, s.kind as u64, 4);
            put(&mut sh, 8, s.flags, 8);
            put(&mut sh, 16, s.addr, 8);
            put(&mut sh, 24, new_offsets[old_si] as u64, 8);
            put(&mut sh, 32, new_sizes[old_si] as u64, 8);
            put(&mut sh, 40, sh_link as u64, 4);
            put(&mut sh, 44, sh_info as u64, 4);
            put(&mut sh, 48, s.align, 8);
            put(&mut sh, 56, s.stride as u64, 8);
        }
        out.extend_from_slice(&sh);
    }

    // Program header table at the end, matching NVIDIA's layout.
    pad_to(&mut out, 8);
    let new_phoff = out.len();
    let new_phnum: usize = if has_rw { 4 } else { 3 };
    let ph_bytes = new_phnum * 56;
    let push_ph = |out: &mut Vec<u8>,
                   p_type: u32,
                   p_flags: u32,
                   off: usize,
                   filesz: usize,
                   memsz: usize,
                   align: usize| {
        let mut ph = [0u8; 56];
        put(&mut ph, 0, p_type as u64, 4);
        put(&mut ph, 4, p_flags as u64, 4);
        put(&mut ph, 8, off as u64, 8);
        put(&mut ph, 32, filesz as u64, 8);
        put(&mut ph, 40, memsz as u64, 8);
        put(&mut ph, 48, align as u64, 8);
        out.extend_from_slice(&ph);
    };
    push_ph(&mut out, PT_PHDR, 5, new_phoff, ph_bytes, ph_bytes, 8);
    push_ph(
        &mut out,
        PT_LOAD,
        5,
        rx_start,
        rx_end - rx_start,
        rx_end - rx_start,
        rx_align,
    );
    if has_rw {
        push_ph(
            &mut out, PT_LOAD, 6, rw_start, rw_filesz, rw_memsz, rw_align,
        );
    }
    push_ph(&mut out, PT_LOAD, 5, new_phoff, ph_bytes, ph_bytes, 8);

    // Patch ELF64 header.
    out[..64].copy_from_slice(&elf.image[..64]);
    let new_shstrndx = old_to_new_sec[elf.names].unwrap();
    put(&mut out, 32, new_phoff as u64, 8);
    put(&mut out, 40, new_shoff as u64, 8);
    put(&mut out, 54, 56, 2);
    put(&mut out, 56, new_phnum as u64, 2);
    put(&mut out, 58, 64, 2);
    put(&mut out, 60, new_secs_old_idx.len() as u64, 2);
    put(&mut out, 62, new_shstrndx as u64, 2);
    Ok(Some(out))
}

fn validate_pruned_cubin(image: &[u8]) -> ExportResult<()> {
    let elf = Elf::parse(image)?;
    let phoff = number(image, 32, 8)? as usize;
    let phentsize = number(image, 54, 2)? as usize;
    let phnum = number(image, 56, 2)? as usize;
    if phentsize != 56
        || phnum == 0
        || phoff
            .checked_add(phnum * phentsize)
            .is_none_or(|end| end > image.len())
    {
        return Err(invalid("pruned cubin has invalid program header table"));
    }
    for pi in 0..phnum {
        let p = phoff + pi * phentsize;
        let p_offset = number(image, p + 8, 8)? as usize;
        let p_filesz = number(image, p + 32, 8)? as usize;
        let p_memsz = number(image, p + 40, 8)? as usize;
        let p_align = number(image, p + 48, 8)? as usize;
        if p_filesz > p_memsz
            || p_offset
                .checked_add(p_filesz)
                .is_none_or(|end| end > image.len())
            || p_align == 0
            || !p_align.is_power_of_two()
            || p_offset % p_align != 0
        {
            return Err(invalid("pruned cubin has invalid program header extent"));
        }
    }

    let mut symtab_idx = None;
    for (si, s) in elf.sections.iter().enumerate().skip(1) {
        let name = elf.string(elf.names, s.name)?;
        if s.kind != SHT_NOBITS {
            elf.contents(si)?;
            let align = s.align.max(1) as usize;
            if s.offset % align != 0 {
                return Err(invalid("pruned cubin section violates alignment"));
            }
        }
        if s.link >= elf.sections.len() {
            return Err(invalid("pruned cubin section sh_link out of bounds"));
        }
        if sh_info_is_section(s, name) && s.info != 0 && (s.info as usize) >= elf.sections.len() {
            return Err(invalid("pruned cubin section sh_info out of bounds"));
        }
        if s.kind == SHT_SYMTAB {
            if symtab_idx.is_some() {
                return Err(invalid("pruned cubin has duplicate symbol tables"));
            }
            symtab_idx = Some(si);
        }
    }

    let symtab_idx =
        symtab_idx.ok_or_else(|| invalid("pruned cubin is missing a symbol table"))?;
    let symtab = &elf.sections[symtab_idx];
    let strtab_idx = symtab.link;
    if symtab.stride != 24 || symtab.size % 24 != 0 {
        return Err(invalid("pruned cubin has invalid symbol table geometry"));
    }
    let sym_bytes = elf.contents(symtab_idx)?;
    let sym_count = sym_bytes.len() / 24;
    let mut zeroed_syms = vec![false; sym_count];
    for (idx, chunk) in sym_bytes.chunks_exact(24).enumerate() {
        let st_name = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) as usize;
        let st_info = chunk[4];
        let st_shndx = u16::from_le_bytes([chunk[6], chunk[7]]);
        elf.string(strtab_idx, st_name)?;
        if st_shndx != 0 && st_shndx < SHN_LORESERVE && (st_shndx as usize) >= elf.sections.len() {
            return Err(invalid("pruned cubin symbol st_shndx out of bounds"));
        }
        if idx > 0 && st_name == 0 && (st_info & 0x0f) == 0 && st_shndx == 0 {
            zeroed_syms[idx] = true;
        }
    }

    for (si, s) in elf.sections.iter().enumerate().skip(1) {
        if s.kind != SHT_REL && s.kind != SHT_RELA {
            continue;
        }
        if s.link != symtab_idx || (s.info as usize) >= elf.sections.len() {
            return Err(invalid("pruned cubin relocation header is out of bounds"));
        }
        let stride = if s.kind == SHT_REL { 16 } else { 24 };
        let rel_bytes = elf.contents(si)?;
        if rel_bytes.len() % stride != 0 {
            return Err(invalid("pruned cubin relocation table is misaligned"));
        }
        for chunk in rel_bytes.chunks_exact(stride) {
            let r_info = u64::from_le_bytes(chunk[8..16].try_into().unwrap());
            let r_sym = (r_info >> 32) as usize;
            if r_sym >= sym_count || zeroed_syms[r_sym] {
                return Err(invalid("pruned cubin relocation targets dropped symbol"));
            }
        }
    }

    Ok(())
}

/// Strip debug sections and assertion filenames, then compact out unreferenced
/// kernel sections when the cubin follows standard NVIDIA ELF64 layout.
///
/// Standalone modules (`keep_functions` empty) and cubins with stripped section
/// names, missing program headers, Mercury sections, indirect-call metadata, or
/// non-standard segment layouts are returned debug-stripped without structural
/// pruning.
pub(crate) fn strip_and_prune(
    image: &[u8],
    keep_functions: &BTreeSet<&str>,
) -> ExportResult<Vec<u8>> {
    let clean = strip_debug(image)?;
    if keep_functions.is_empty() {
        return Ok(clean);
    }
    match try_prune_unused_kernels(&clean, keep_functions)? {
        Some(pruned) => {
            validate_pruned_cubin(&pruned)?;
            Ok(pruned)
        }
        None => Ok(clean),
    }
}

fn try_prune_unused_kernels(
    image: &[u8],
    keep_functions: &BTreeSet<&str>,
) -> ExportResult<Option<Vec<u8>>> {
    let elf = Elf::parse(image)?;
    let Some(layout) = parse_prunable_layout(&elf, keep_functions)? else {
        return Ok(None);
    };
    let Some(keep_text) = compute_reachable_text(&elf, &layout)? else {
        return Ok(None);
    };
    emit_pruned_cubin(&elf, &layout, &keep_text)
}


const ET_REL: u16 = 1;
const ET_EXEC: u16 = 2;
const STB_LOCAL: u8 = 0;
const STB_GLOBAL: u8 = 1;
const STB_WEAK: u8 = 2;
const STT_FUNC: u8 = 2;
const EF_CUDA_MERCURY: u32 = 0x0001_0000;
const EIATTR_FRAME_SIZE: u8 = 0x11;
const EIATTR_MIN_STACK_SIZE: u8 = 0x12;
const EIATTR_CRS_STACK_SIZE: u8 = 0x1e;
const EIATTR_MAX_STACK_SIZE: u8 = 0x23;
const EIATTR_REGCOUNT: u8 = 0x2f;
/// Stack attribute value the CUDA toolchain records for a call tree it cannot bound statically;
/// Helios core loading rejects kernels carrying it when sizing `CU_LIMIT_STACK_SIZE`.
const UNBOUNDED_STACK_SENTINEL: u32 = 0xffff_ffff;
const NVJITLINK_INPUT_CUBIN: c_int = 1;
const NVJITLINK_SUCCESS: c_int = 0;
/// Upper bound on input modules linked into one fat cubin.
const MAX_MODULES_PER_FAT_CUBIN: usize = 256;
/// Upper bound on summed input cubin bytes linked into one fat cubin.
const MAX_INPUT_BYTES_PER_FAT_CUBIN: usize = 16 << 20;
/// Smallest bucket worth linking; a single module stays standalone.
const MIN_MODULES_TO_LINK: usize = 2;

fn is_cuda_reserved_smem_symbol(name: &str) -> bool {
    name.starts_with(".nv.reservedSmem.") || name.starts_with("__nv_reservedSMEM_")
}

fn is_cuda_et_rel_linker_symbol(name: &str) -> bool {
    matches!(
        name,
        "__UFT"
            | "__UFT_END"
            | "__UFT_OFFSET"
            | "__UFT_CANONICAL"
            | "__UDT"
            | "__UDT_END"
            | "__UDT_OFFSET"
            | "__UDT_CANONICAL"
    )
}

/// Per-function `.nv.info` metadata verified for strict parity across offline linking.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct FunctionNvInfoAttrs {
    pub frame_size: Option<u32>,
    pub min_stack_size: Option<u32>,
    pub max_stack_size: Option<u32>,
    pub regcount: Option<u32>,
    pub has_conflicting_duplicate: bool,
}

impl FunctionNvInfoAttrs {
    /// Record one attribute value. Duplicates keep the largest value, as Helios stack analysis
    /// does, and differing duplicates set `conflict`.
    fn record(slot: &mut Option<u32>, conflict: &mut bool, value: u32) {
        if let Some(prev) = *slot {
            if prev != value {
                *conflict = true;
                *slot = Some(prev.max(value));
            }
        } else {
            *slot = Some(value);
        }
    }

    fn has_nonzero_stack(&self) -> bool {
        self.frame_size.is_some_and(|v| v != 0)
            || self.min_stack_size.is_some_and(|v| v != 0)
            || self.max_stack_size.is_some_and(|v| v != 0)
    }

    fn has_unbounded_stack(&self) -> bool {
        [self.frame_size, self.min_stack_size, self.max_stack_size]
            .contains(&Some(UNBOUNDED_STACK_SENTINEL))
    }
}

/// Metadata extracted from one cubin ELF64 image to determine fat-cubin consolidation eligibility.
#[derive(Clone, Debug)]
pub(crate) struct StatelessCubinInfo {
    pub e_type: u16,
    pub e_flags: u32,
    pub sm_arch: Option<u32>,
    pub defined_global_symbols: BTreeSet<String>,
    pub defined_global_functions: BTreeSet<String>,
    pub finalized_text_functions: BTreeSet<String>,
    pub has_undef_global_symbols: bool,
    pub is_stateful: bool,
    pub is_pure_mercury: bool,
    /// `SHN_XINDEX` symbol indices or a missing or duplicate `SHT_SYMTAB`; checked on every
    /// linker input and output.
    pub has_invalid_symbol_layout: bool,
    /// An `SHT_CUDA_PROTOTYPE` (`.nv.prototype`) section, which `ET_EXEC` inputs cannot carry
    /// through `ET_REL` conversion.
    pub has_cuda_prototype: bool,
    pub has_malformed_nv_info: bool,
    pub has_nonzero_stack_or_calls: bool,
    /// Any frame, minimum, maximum, or CRS stack attribute equal to `UNBOUNDED_STACK_SENTINEL`.
    pub has_unbounded_stack: bool,
    pub reserved_smem_cap: u64,
    pub reserved_smem_profile: Vec<(String, u64, u64)>,
    pub shared_section_sizes: BTreeMap<String, u64>,
    /// `(sh_size file offset, sh_size)` of every non-reserved `.nv.shared.<fn>` section header.
    pub shared_section_headers: Vec<(usize, u64)>,
    pub nv_info_attrs: BTreeMap<String, FunctionNvInfoAttrs>,
}

impl StatelessCubinInfo {
    /// `SHT_CUDA_PROTOTYPE` sections or invalid symbol layouts.
    fn has_non_relocatable_layout(&self) -> bool {
        self.has_cuda_prototype || self.has_invalid_symbol_layout
    }

    /// Any symbol with differing duplicate frame, stack, or register records, including records
    /// of a local and a global function that share one name.
    fn has_conflicting_nv_info(&self) -> bool {
        self.nv_info_attrs.values().any(|attrs| attrs.has_conflicting_duplicate)
    }
}

/// Inspect an ELF64 cubin for offline fat-cubin linking eligibility.
///
/// Reuses `global_symbols_inner` and `has_module_state_sections_inner` so any module carrying
/// `.nv.global*`, `.nv.texref*`, `.nv.surfref*`, `.nv.samplerref*`, non-parameter `.nv.constant*`,
/// `.bss*`, `.data*`, or Mercury state counterparts is classified as stateful and left standalone.
pub(crate) fn inspect_for_consolidation(image: &[u8]) -> ExportResult<StatelessCubinInfo> {
    let elf = Elf::parse(image)?;
    let e_type = number(image, 16, 2)? as u16;
    let e_machine = number(image, 18, 2)?;
    if e_machine != EM_CUDA {
        return Err(invalid("expected an EM_CUDA cubin image"));
    }
    let e_flags = number(image, 48, 4)? as u32;
    let abi_version = image[8];
    let sm_raw = if abi_version >= 8 {
        (e_flags >> 8) & 0xff
    } else {
        e_flags & 0xff
    };
    let sm_arch = (sm_raw >= 50).then_some(sm_raw);

    let globals = elf.global_symbols_inner()?;
    let has_state_sections = elf.has_module_state_sections_inner()?;
    let is_stateful = !globals.is_empty() || has_state_sections;

    let mut is_pure_mercury = abi_version >= 8 && (e_flags & EF_CUDA_MERCURY) != 0;
    let mut has_merc_symtab = false;
    let mut has_invalid_symbol_layout = false;
    let mut has_cuda_prototype = false;
    let mut has_malformed_nv_info = false;
    let mut has_nonzero_stack_or_calls = false;
    let mut has_unbounded_stack = false;
    let mut finalized_text_functions = BTreeSet::new();
    let mut shared_section_sizes = BTreeMap::new();
    let mut shared_section_headers = Vec::new();
    let mut reserved_smem_profile: Vec<(String, u64, u64)> = Vec::new();
    let mut symtab_idx: Option<usize> = None;
    // Helios reads stack records from every `.nv.info` section, so all of them are parsed here.
    let mut global_nvinfo_indices: Vec<usize> = Vec::new();

    for (si, s) in elf.sections.iter().enumerate() {
        let name = elf.string(elf.names, s.name)?;
        if s.kind == SHT_CUDA_MERC_SYMTAB || name == b".nv.merc.symtab" {
            has_merc_symtab = true;
        }
        if s.kind == SHT_CUDA_PROTOTYPE || name == b".nv.prototype" {
            has_cuda_prototype = true;
        }
        if s.kind == SHT_CUDA_CALLGRAPH && s.size > 0 {
            let has_edges = elf.contents(si).map_or(true, |raw| {
                raw.len() % 8 != 0
                    || raw.chunks_exact(8).any(|chunk| {
                        let a = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                        let b = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
                        !(a == 0 && b >= 0xffff_fff0)
                    })
            });
            if has_edges {
                has_nonzero_stack_or_calls = true;
            }
        }
        if s.kind == SHT_SYMTAB {
            if symtab_idx.is_some() {
                has_invalid_symbol_layout = true;
            }
            symtab_idx = Some(si);
        }
        if name == b".nv.info" && s.kind == SHT_CUDA_INFO {
            global_nvinfo_indices.push(si);
        }
        if name.starts_with(b".nv.info.") && s.kind == SHT_CUDA_INFO {
            if let Ok(raw) = elf.contents(si)
                && let Some(records) = parse_eiattr_records(raw)
            {
                for rec in records {
                    if rec.attr != EIATTR_CRS_STACK_SIZE {
                        continue;
                    }
                    // Helios reads this attribute only from a 4-byte SVAL payload and skips other
                    // formats, so any other shape could hide a stack requirement from its analysis.
                    if rec.fmt != 4 || rec.raw.len() != 8 {
                        has_malformed_nv_info = true;
                        continue;
                    }
                    let value =
                        u32::from_le_bytes([rec.raw[4], rec.raw[5], rec.raw[6], rec.raw[7]]);
                    if value == UNBOUNDED_STACK_SENTINEL {
                        has_unbounded_stack = true;
                    }
                    if value != 0 {
                        has_nonzero_stack_or_calls = true;
                    }
                }
            } else {
                has_malformed_nv_info = true;
            }
        }
        if let Some(rest) = name.strip_prefix(b".text.")
            && let Ok(fn_name) = std::str::from_utf8(rest)
        {
            finalized_text_functions.insert(fn_name.to_owned());
        }
        if let Some(rest) = name.strip_prefix(b".nv.shared.reserved.")
            && let Ok(key) = std::str::from_utf8(rest)
        {
            reserved_smem_profile.push((
                format!("sec:.nv.shared.reserved.{key}"),
                s.flags,
                s.size as u64,
            ));
        } else if name.starts_with(b".nv.shared.") && !name.starts_with(b".nv.shared.reserved.") {
            shared_section_headers.push((elf.offset + si * 64 + 32, s.size as u64));
            if let Ok(fn_name) = std::str::from_utf8(&name[b".nv.shared.".len()..]) {
                shared_section_sizes.insert(fn_name.to_owned(), s.size as u64);
            }
        }
    }

    // Pure Mercury-only images carry Mercury symbol tables without finalized SASS `.text.<fn>`
    // sections (unlike CUDA 13 CAPMERC cubins which embed both finalized SASS and Mercury sections).
    if has_merc_symtab && finalized_text_functions.is_empty() {
        is_pure_mercury = true;
    }

    let mut defined_global_symbols = BTreeSet::new();
    let mut defined_global_functions = BTreeSet::new();
    let mut has_undef_global_symbols = false;
    let mut reserved_smem_cap = 0u64;

    // Build symbol index -> name map for standard .symtab to decode `.nv.info`.
    let mut sym_names_by_index: Vec<String> = Vec::new();
    if let Some(st_idx) = symtab_idx {
        let st_sec = &elf.sections[st_idx];
        if st_sec.link == 0
            || st_sec.link >= elf.sections.len()
            || st_sec.stride != 24
            || st_sec.size % 24 != 0
        {
            return Err(invalid("invalid cubin symbol table"));
        }
        let raw_syms = elf.contents(st_idx)?;
        sym_names_by_index.reserve(raw_syms.len() / 24);
        for chunk in raw_syms.chunks_exact(24) {
            let st_name = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) as usize;
            let st_shndx = u16::from_le_bytes([chunk[6], chunk[7]]);
            if st_shndx == SHN_XINDEX {
                has_invalid_symbol_layout = true;
            }
            let nm = elf
                .string(st_sec.link, st_name)
                .ok()
                .and_then(|b| std::str::from_utf8(b).ok())
                .unwrap_or("")
                .to_owned();
            sym_names_by_index.push(nm);
        }
    } else {
        has_invalid_symbol_layout = true;
    }

    for (sym_off, _, name, sym_type, shndx, sym_val, sym_size) in elf.symbols(true)? {
        let bind = image[sym_off + 4] >> 4;
        let Ok(name_str) = std::str::from_utf8(name) else {
            continue;
        };
        if name_str.is_empty() {
            continue;
        }
        if bind == STB_LOCAL && sym_type == STT_FUNC && shndx != 0 {
            has_nonzero_stack_or_calls = true;
            continue;
        }
        if bind != STB_GLOBAL && bind != STB_WEAK {
            continue;
        }
        if is_cuda_reserved_smem_symbol(name_str) {
            reserved_smem_profile.push((
                format!("sym:{name_str}"),
                sym_val,
                sym_size as u64,
            ));
            if name_str == ".nv.reservedSmem.cap" {
                reserved_smem_cap = reserved_smem_cap.max(sym_val);
            }
        }
        if shndx == 0 {
            // Allow ONLY CUDA reserved-SMEM symbols (and standard CUDA UFT/UDT weak
            // linker placeholders on unlinked ET_REL inputs) to remain undefined; any other
            // global or weak undefined symbol blocks consolidation.
            let allow_undef = is_cuda_reserved_smem_symbol(name_str)
                || (e_type == ET_REL && bind == STB_WEAK && is_cuda_et_rel_linker_symbol(name_str));
            if !allow_undef {
                has_undef_global_symbols = true;
            }
            continue;
        }
        // Track all global and weak definitions for bucket collision avoidance;
        // ONLY weak non-function CUDA reserved-SMEM aliases may coalesce across cubins.
        let allow_reserved_weak_merge =
            bind == STB_WEAK && sym_type != STT_FUNC && is_cuda_reserved_smem_symbol(name_str);
        if !allow_reserved_weak_merge {
            defined_global_symbols.insert(name_str.to_owned());
        }
        if sym_type == STT_FUNC {
            defined_global_functions.insert(name_str.to_owned());
        }
    }

    // Parse per-symbol frame/stack/regcount attributes from every `.nv.info` section. Records of
    // these attributes in any shape other than an 8-byte SVAL payload mark the image malformed,
    // matching the Helios stack analyzer's rejection of such records.
    let mut nv_info_attrs: BTreeMap<String, FunctionNvInfoAttrs> = BTreeMap::new();
    for info_idx in global_nvinfo_indices {
        let Some(records) = elf.contents(info_idx).ok().and_then(parse_eiattr_records) else {
            has_malformed_nv_info = true;
            continue;
        };
        for rec in records {
            if !matches!(
                rec.attr,
                EIATTR_FRAME_SIZE | EIATTR_MIN_STACK_SIZE | EIATTR_MAX_STACK_SIZE | EIATTR_REGCOUNT
            ) {
                continue;
            }
            if rec.fmt != 4 || rec.raw.len() != 12 {
                has_malformed_nv_info = true;
                continue;
            }
            let sym_idx =
                u32::from_le_bytes([rec.raw[4], rec.raw[5], rec.raw[6], rec.raw[7]]) as usize;
            let value = u32::from_le_bytes([rec.raw[8], rec.raw[9], rec.raw[10], rec.raw[11]]);
            if rec.attr != EIATTR_REGCOUNT && value == UNBOUNDED_STACK_SENTINEL {
                has_unbounded_stack = true;
            }
            let Some(sym_name) = sym_names_by_index.get(sym_idx).filter(|s| !s.is_empty()) else {
                has_malformed_nv_info = true;
                continue;
            };
            let entry = nv_info_attrs.entry(sym_name.clone()).or_default();
            let slot = match rec.attr {
                EIATTR_FRAME_SIZE => &mut entry.frame_size,
                EIATTR_MIN_STACK_SIZE => &mut entry.min_stack_size,
                EIATTR_MAX_STACK_SIZE => &mut entry.max_stack_size,
                _ => &mut entry.regcount,
            };
            FunctionNvInfoAttrs::record(slot, &mut entry.has_conflicting_duplicate, value);
        }
    }
    if nv_info_attrs
        .values()
        .any(|attrs| attrs.has_nonzero_stack() || attrs.has_conflicting_duplicate)
    {
        has_nonzero_stack_or_calls = true;
    }

    reserved_smem_profile.sort();
    reserved_smem_profile.dedup();

    Ok(StatelessCubinInfo {
        e_type,
        e_flags,
        sm_arch,
        defined_global_symbols,
        defined_global_functions,
        finalized_text_functions,
        has_undef_global_symbols,
        is_stateful,
        is_pure_mercury,
        has_invalid_symbol_layout,
        has_cuda_prototype,
        has_malformed_nv_info,
        has_nonzero_stack_or_calls,
        has_unbounded_stack,
        reserved_smem_cap,
        reserved_smem_profile,
        shared_section_sizes,
        shared_section_headers,
        nv_info_attrs,
    })
}

/// Convert a standalone linked cubin (`ET_EXEC`) into a relocatable ELF object (`ET_REL`) so
/// `nvJitLink` retains and links its entry-point sections instead of skipping
/// executable images.
///
/// `info` is the `inspect_for_consolidation` result for `image`. Relocatable (`ET_REL`) inputs are
/// borrowed unchanged. Standalone `ET_EXEC` cubins are rejected when they are pure Mercury images,
/// use non-relocatable layouts (`.nv.prototype` / `SHN_XINDEX`), or carry non-zero stack frames /
/// internal callees (which `libnvJitLink` would zero on `ET_EXEC` re-linking). For finalized
/// `ET_EXEC` cubins whose `.nv.shared.<fn>` section headers already bake in `.nv.reservedSmem.cap`
/// (e.g. `0x400` B on SM120), that cap is subtracted before re-linking so finalization adds it
/// exactly once instead of double-counting it.
pub(crate) fn prepare_relocatable_cubin<'a>(
    image: &'a [u8],
    info: &StatelessCubinInfo,
) -> ExportResult<Cow<'a, [u8]>> {
    match info.e_type {
        ET_REL => Ok(Cow::Borrowed(image)),
        ET_EXEC => {
            if info.is_pure_mercury {
                return Err(invalid(
                    "pure Mercury ET_EXEC cubin cannot be converted to ET_REL for offline linking",
                ));
            }
            if info.has_non_relocatable_layout() || info.has_malformed_nv_info {
                return Err(invalid(
                    "cubin layout is not safely relocatable for offline linking",
                ));
            }
            if info.has_nonzero_stack_or_calls {
                return Err(invalid(
                    "ET_EXEC cubin with non-zero stack frame or callees stays standalone",
                ));
            }
            let mut rel = image.to_vec();
            put(&mut rel, 16, u64::from(ET_REL), 2);
            // Clear program header table fields on ET_REL objects.
            put(&mut rel, 32, 0, 8); // e_phoff
            put(&mut rel, 54, 0, 2); // e_phentsize
            put(&mut rel, 56, 0, 2); // e_phnum

            if info.reserved_smem_cap > 0 {
                for &(size_offset, sh_size) in &info.shared_section_headers {
                    let adjusted = sh_size.checked_sub(info.reserved_smem_cap).ok_or_else(|| {
                        invalid("cubin .nv.shared section is smaller than .nv.reservedSmem.cap")
                    })?;
                    put(&mut rel, size_offset, adjusted, 8);
                }
            }
            Ok(Cow::Owned(rel))
        }
        other => Err(invalid(format!(
            "unsupported cubin ELF type {other} for offline linking"
        ))),
    }
}

/// Offline CUDA cubin linker interface (implemented by `NvJitLinkBackend`).
pub(crate) trait CubinLinker {
    fn link_cubins(&self, arch: &str, inputs: &[(&str, &[u8])]) -> ExportResult<Vec<u8>>;
    /// Linker name for progress reporting, with its version when known (`libnvJitLink 13.5`).
    fn label(&self) -> String;
}

type NvJitLinkVersionFn = unsafe extern "C" fn(*mut c_uint, *mut c_uint) -> c_int;
type NvJitLinkCreateFn =
    unsafe extern "C" fn(*mut *mut c_void, u32, *const *const c_char) -> c_int;
type NvJitLinkDestroyFn = unsafe extern "C" fn(*mut *mut c_void) -> c_int;
type NvJitLinkAddDataFn =
    unsafe extern "C" fn(*mut c_void, c_int, *const c_void, usize, *const c_char) -> c_int;
type NvJitLinkCompleteFn = unsafe extern "C" fn(*mut c_void) -> c_int;
type NvJitLinkGetSizeFn = unsafe extern "C" fn(*mut c_void, *mut usize) -> c_int;
type NvJitLinkGetBufFn = unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int;
type NvJitLinkGetLogFn = unsafe extern "C" fn(*mut c_void, *mut c_char) -> c_int;

/// Host-side offline cubin linker backed by `libnvJitLink` (requires no GPU context).
pub(crate) struct NvJitLinkBackend {
    _library: Library,
    version: Option<(u32, u32)>,
    create: NvJitLinkCreateFn,
    destroy: NvJitLinkDestroyFn,
    add_data: NvJitLinkAddDataFn,
    complete: NvJitLinkCompleteFn,
    get_cubin_size: NvJitLinkGetSizeFn,
    get_cubin: NvJitLinkGetBufFn,
    get_error_log_size: Option<NvJitLinkGetSizeFn>,
    get_error_log: Option<NvJitLinkGetLogFn>,
}

struct NvJitLinkGuard {
    handle: *mut c_void,
    destroy: NvJitLinkDestroyFn,
}

impl Drop for NvJitLinkGuard {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe {
                (self.destroy)(&mut self.handle);
            }
        }
    }
}

/// File names under which CUDA toolkits and the CUDA wheels ship `libnvJitLink`.
#[cfg(not(windows))]
const NVJITLINK_FILE_NAMES: [&str; 3] = ["libnvJitLink.so", "libnvJitLink.so.13", "libnvJitLink.so.12"];
#[cfg(windows)]
const NVJITLINK_FILE_NAMES: [&str; 2] = ["nvJitLink_130_0.dll", "nvJitLink_120_0.dll"];

/// Toolkit subdirectories holding `libnvJitLink` below `CUDA_HOME` or `CUDA_PATH`, besides the
/// per-platform `targets/<platform>/lib` directories.
#[cfg(not(windows))]
const NVJITLINK_TOOLKIT_DIRS: [&str; 2] = ["lib64", "lib"];
#[cfg(windows)]
const NVJITLINK_TOOLKIT_DIRS: [&str; 2] = ["bin/x64", "bin"];

fn push_unique(paths: &mut Vec<PathBuf>, path: PathBuf) {
    if !paths.contains(&path) {
        paths.push(path);
    }
}

/// Existing `libnvJitLink` files that the Unix dynamic-loader overrides name explicitly, in
/// loader precedence order: `LD_PRELOAD` entries whose file name contains `libnvJitLink`, then
/// the `NVJITLINK_FILE_NAMES` present in each `LD_LIBRARY_PATH` directory.
///
/// Candidates are concrete file paths because the dynamic loader resolves a bare SONAME to any
/// already loaded library with that SONAME (for example a CUDA wheel's `libnvJitLink` loaded by
/// PyTorch or Triton) rather than to the file the override names.
#[cfg(unix)]
fn explicit_nvjitlink_candidates(
    preload: Option<&OsStr>,
    library_path: Option<&OsStr>,
) -> Vec<PathBuf> {
    use std::os::unix::ffi::OsStrExt;
    let mut paths = Vec::new();
    if let Some(preload) = preload {
        for entry in preload
            .as_bytes()
            .split(|byte| *byte == b':' || byte.is_ascii_whitespace())
        {
            let path = Path::new(OsStr::from_bytes(entry));
            let names_nvjitlink = path
                .file_name()
                .is_some_and(|name| name.to_string_lossy().contains("libnvJitLink"));
            if names_nvjitlink && path.is_file() {
                push_unique(&mut paths, path.to_path_buf());
            }
        }
    }
    push_search_path_candidates(&mut paths, library_path);
    paths
}

/// Append the existing `NVJITLINK_FILE_NAMES` files of each directory in `search_path`.
fn push_search_path_candidates(paths: &mut Vec<PathBuf>, search_path: Option<&OsStr>) {
    for dir in search_path.into_iter().flat_map(std::env::split_paths) {
        for name in NVJITLINK_FILE_NAMES {
            let path = dir.join(name);
            if path.is_file() {
                push_unique(paths, path);
            }
        }
    }
}

/// `libnvJitLink` candidates for highest-version selection, in discovery order: existing files
/// in each toolkit root's `NVJITLINK_TOOLKIT_DIRS` and `targets/<platform>/lib`, existing files
/// in each `search_path` directory (`PATH` on Windows), existing mapped files listed in `maps`
/// (the `/proc/self/maps` text), the default Linux toolkit locations, and finally the bare
/// library names resolved by the dynamic loader. Discovery order breaks version ties.
fn ambient_nvjitlink_candidates(
    toolkit_roots: &[PathBuf],
    search_path: Option<&OsStr>,
    maps: Option<&str>,
) -> Vec<PathBuf> {
    let mut paths = Vec::new();
    for root in toolkit_roots {
        let mut dirs: Vec<PathBuf> = NVJITLINK_TOOLKIT_DIRS.iter().map(|dir| root.join(dir)).collect();
        if let Ok(entries) = std::fs::read_dir(root.join("targets")) {
            let mut targets: Vec<PathBuf> = entries
                .filter_map(|entry| entry.ok())
                .map(|entry| entry.path().join("lib"))
                .collect();
            targets.sort();
            dirs.extend(targets);
        }
        for dir in dirs {
            for name in NVJITLINK_FILE_NAMES {
                let path = dir.join(name);
                if path.is_file() {
                    push_unique(&mut paths, path);
                }
            }
        }
    }
    push_search_path_candidates(&mut paths, search_path);
    for line in maps.into_iter().flat_map(str::lines) {
        if let Some(idx) = line.find('/') {
            let path = Path::new(line[idx..].trim());
            let names_nvjitlink = path
                .file_name()
                .is_some_and(|name| name.to_string_lossy().contains("libnvJitLink"));
            if names_nvjitlink && path.is_file() {
                push_unique(&mut paths, path.to_path_buf());
            }
        }
    }
    #[cfg(not(windows))]
    for path in ["/usr/local/cuda/lib64/libnvJitLink.so", "/opt/cuda/lib64/libnvJitLink.so"] {
        let path = Path::new(path);
        if path.is_file() {
            push_unique(&mut paths, path.to_path_buf());
        }
    }
    for name in NVJITLINK_FILE_NAMES {
        push_unique(&mut paths, PathBuf::from(name));
    }
    paths
}

/// Index of the highest `(major, minor)` version, keeping the earliest index on ties. A library
/// that does not report its version ranks below every library that does.
fn highest_version_index(versions: &[Option<(u32, u32)>]) -> Option<usize> {
    let mut best: Option<usize> = None;
    for (index, version) in versions.iter().enumerate() {
        if best.is_none_or(|best| *version > versions[best]) {
            best = Some(index);
        }
    }
    best
}

impl NvJitLinkBackend {
    fn resolve_symbol<T: Copy>(
        library: &Library,
        base: &str,
        suffixes: &[String],
    ) -> Option<T> {
        for suffix in suffixes {
            let name = if suffix.is_empty() {
                format!("{base}\0")
            } else {
                format!("__{base}_{suffix}\0")
            };
            if let Ok(sym) = unsafe { library.get::<T>(name.as_bytes()) } {
                return Some(*sym);
            }
        }
        None
    }

    /// Load `libnvJitLink` for offline linking. On Unix, the first loadable file named by the
    /// dynamic loader overrides (`explicit_nvjitlink_candidates`) wins. Otherwise every loadable
    /// `ambient_nvjitlink_candidates` library is opened and the one reporting the highest
    /// version is kept, because which cubins link depends on the `libnvJitLink` version. Windows
    /// `PATH` is only an ambient location, so it never overrides the toolkit that `[paths] cuda`
    /// selects through `CUDA_HOME` and `CUDA_PATH`.
    pub(crate) fn load() -> Option<Self> {
        #[cfg(unix)]
        if let Some(backend) = explicit_nvjitlink_candidates(
            std::env::var_os("LD_PRELOAD").as_deref(),
            std::env::var_os("LD_LIBRARY_PATH").as_deref(),
        )
        .iter()
        .find_map(|path| Self::open(path))
        {
            return Some(backend);
        }

        let mut toolkit_roots = Vec::new();
        for variable in ["CUDA_HOME", "CUDA_PATH"] {
            if let Some(root) = std::env::var_os(variable).filter(|root| !root.is_empty()) {
                push_unique(&mut toolkit_roots, PathBuf::from(root));
            }
        }
        #[cfg(windows)]
        let search_path = std::env::var_os("PATH");
        #[cfg(not(windows))]
        let search_path: Option<std::ffi::OsString> = None;
        let maps = std::fs::read_to_string("/proc/self/maps").ok();
        let mut loaded: Vec<Self> =
            ambient_nvjitlink_candidates(&toolkit_roots, search_path.as_deref(), maps.as_deref())
                .iter()
                .filter_map(|path| Self::open(path))
                .collect();
        let versions: Vec<_> = loaded.iter().map(|backend| backend.version).collect();
        let best = highest_version_index(&versions)?;
        Some(loaded.swap_remove(best))
    }

    /// Open `path` (a file path or a bare library name for the dynamic loader) and resolve the
    /// `nvJitLink` entry points; `None` when the library does not load or lacks one of them.
    fn open(path: &Path) -> Option<Self> {
        let library = unsafe { Library::new(path) }.ok()?;
        let mut suffixes = Vec::new();
        let mut version = None;
        if let Ok(ver_fn) = unsafe { library.get::<NvJitLinkVersionFn>(b"nvJitLinkVersion\0") } {
            let (mut major, mut minor) = (0u32, 0u32);
            if unsafe { ver_fn(&mut major, &mut minor) } == NVJITLINK_SUCCESS && major > 0 {
                version = Some((major, minor));
                suffixes.push(format!("{major}_{minor}"));
                for m in (0..minor).rev() {
                    suffixes.push(format!("{major}_{m}"));
                }
            }
        }
        for fallback in ["13_0", "12_9", "12_8", "12_6", "12_4", "12_3", "12_0", ""] {
            if !suffixes.iter().any(|s| s == fallback) {
                suffixes.push(fallback.to_owned());
            }
        }

        let create = Self::resolve_symbol(&library, "nvJitLinkCreate", &suffixes)?;
        let destroy = Self::resolve_symbol(&library, "nvJitLinkDestroy", &suffixes)?;
        let add_data = Self::resolve_symbol(&library, "nvJitLinkAddData", &suffixes)?;
        let complete = Self::resolve_symbol(&library, "nvJitLinkComplete", &suffixes)?;
        let get_cubin_size =
            Self::resolve_symbol(&library, "nvJitLinkGetLinkedCubinSize", &suffixes)?;
        let get_cubin = Self::resolve_symbol(&library, "nvJitLinkGetLinkedCubin", &suffixes)?;
        let get_error_log_size =
            Self::resolve_symbol(&library, "nvJitLinkGetErrorLogSize", &suffixes);
        let get_error_log = Self::resolve_symbol(&library, "nvJitLinkGetErrorLog", &suffixes);
        Some(Self {
            _library: library,
            version,
            create,
            destroy,
            add_data,
            complete,
            get_cubin_size,
            get_cubin,
            get_error_log_size,
            get_error_log,
        })
    }

    /// `(major, minor)` reported by `nvJitLinkVersion`, when the library exports it.
    pub(crate) fn version(&self) -> Option<(u32, u32)> {
        self.version
    }

    fn read_error_log(&self, handle: *mut c_void) -> String {
        let (Some(get_size), Some(get_log)) = (self.get_error_log_size, self.get_error_log) else {
            return String::new();
        };
        let mut size = 0usize;
        if unsafe { get_size(handle, &mut size) } != NVJITLINK_SUCCESS || size == 0 {
            return String::new();
        }
        let mut buf = vec![0u8; size];
        if unsafe { get_log(handle, buf.as_mut_ptr().cast()) } != NVJITLINK_SUCCESS {
            return String::new();
        }
        if let Some(nul) = buf.iter().position(|&b| b == 0) {
            buf.truncate(nul);
        }
        String::from_utf8_lossy(&buf).trim().to_owned()
    }
}

impl CubinLinker for NvJitLinkBackend {
    fn label(&self) -> String {
        match self.version {
            Some((major, minor)) => format!("libnvJitLink {major}.{minor}"),
            None => "libnvJitLink".to_owned(),
        }
    }

    fn link_cubins(&self, arch: &str, inputs: &[(&str, &[u8])]) -> ExportResult<Vec<u8>> {
        let arch_opt = CString::new(format!("-arch={arch}"))
            .map_err(|_| invalid("invalid arch option"))?;
        let opts = [arch_opt.as_ptr()];
        let mut handle = std::ptr::null_mut();
        let rc = unsafe { (self.create)(&mut handle, opts.len() as u32, opts.as_ptr()) };
        if rc != NVJITLINK_SUCCESS {
            return Err(invalid(format!("nvJitLinkCreate({arch}) failed with code {rc}")));
        }
        let guard = NvJitLinkGuard {
            handle,
            destroy: self.destroy,
        };
        for &(name, data) in inputs {
            let cname = CString::new(name).map_err(|_| invalid("invalid input name"))?;
            let rc = unsafe {
                (self.add_data)(
                    guard.handle,
                    NVJITLINK_INPUT_CUBIN,
                    data.as_ptr().cast(),
                    data.len(),
                    cname.as_ptr(),
                )
            };
            if rc != NVJITLINK_SUCCESS {
                let log = self.read_error_log(guard.handle);
                return Err(invalid(format!("nvJitLinkAddData({name}) failed ({rc}): {log}")));
            }
        }
        let rc = unsafe { (self.complete)(guard.handle) };
        if rc != NVJITLINK_SUCCESS {
            let log = self.read_error_log(guard.handle);
            return Err(invalid(format!("nvJitLinkComplete failed ({rc}): {log}")));
        }
        let mut out_size = 0usize;
        let rc = unsafe { (self.get_cubin_size)(guard.handle, &mut out_size) };
        if rc != NVJITLINK_SUCCESS || out_size == 0 {
            return Err(invalid(format!("nvJitLinkGetLinkedCubinSize failed ({rc})")));
        }
        let mut out = vec![0u8; out_size];
        let rc = unsafe { (self.get_cubin)(guard.handle, out.as_mut_ptr().cast()) };
        if rc != NVJITLINK_SUCCESS {
            return Err(invalid(format!("nvJitLinkGetLinkedCubin failed ({rc})")));
        }
        Ok(out)
    }
}

/// Discover the offline cubin linker (`NvJitLinkBackend::load`).
pub(crate) fn discover_cubin_linker() -> Option<Box<dyn CubinLinker>> {
    NvJitLinkBackend::load().map(|linker| Box::new(linker) as Box<dyn CubinLinker>)
}

/// Summary statistics emitted after stateless fat-cubin consolidation. Every eligible module is
/// counted exactly once as consolidated, singleton, or fallback.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct ConsolidationStats {
    /// Discovered stateless modules admitted to a linker bucket.
    pub eligible_modules: usize,
    /// Modules replaced by a fat cubin.
    pub consolidated_modules: usize,
    pub fat_cubins: usize,
    /// Modules alone in their bucket; they remain standalone without a link attempt.
    pub singleton_modules: usize,
    /// Modules in buckets of two or more whose link or post-link verification failed; they
    /// remain standalone.
    pub fallback_modules: usize,
    /// Buckets whose link or post-link verification failed.
    pub failed_buckets: usize,
    /// Failure of the first failed bucket, whitespace-collapsed and at most
    /// `MAX_FAILURE_CHARS` characters long.
    pub first_failure: Option<String>,
}

/// Longest bucket failure description kept in `ConsolidationStats::first_failure`.
const MAX_FAILURE_CHARS: usize = 240;

/// `reason` with whitespace runs collapsed to single spaces, truncated to `MAX_FAILURE_CHARS`.
fn concise_failure(reason: &str) -> String {
    let collapsed = reason.split_whitespace().collect::<Vec<_>>().join(" ");
    match collapsed.char_indices().nth(MAX_FAILURE_CHARS) {
        Some((end, _)) => format!("{}…", &collapsed[..end]),
        None => collapsed,
    }
}

/// Candidate linker target strings for `sm_arch`: always try baseline `sm_{sm}` first so
/// baseline cubins are never promoted to arch-specific `sm_{sm}a`; only retry with `sm_{sm}a`
/// when linking `sm >= 90` inputs containing arch-specific instructions rejected under baseline.
fn target_arch_candidates_for_sm(sm: u32) -> Vec<String> {
    if sm >= 90 {
        vec![format!("sm_{sm}"), format!("sm_{sm}a")]
    } else {
        vec![format!("sm_{sm}")]
    }
}

fn nv_info_parity_matches(
    input_e_type: u16,
    input: Option<&FunctionNvInfoAttrs>,
    linked: Option<&FunctionNvInfoAttrs>,
) -> bool {
    let rejected = |attrs: &FunctionNvInfoAttrs| {
        attrs.has_conflicting_duplicate || attrs.has_unbounded_stack()
    };
    if input.is_some_and(rejected) || linked.is_some_and(rejected) {
        return false;
    }
    let (Some(inp), Some(out)) = (input, linked) else {
        return false;
    };
    if inp.frame_size != out.frame_size {
        return false;
    }
    if input_e_type == ET_REL {
        // Genuine ET_REL objects propagate callee regcounts and finalize call-tree stack bounds
        // during link finalization, so register counts and maximum stack sizes may grow, and a
        // placeholder 0 maximum may be omitted. Helios requires at least one finalized bound
        // (EIATTR_MIN_STACK_SIZE or EIATTR_MAX_STACK_SIZE) so frame-only records are never
        // accepted; `helios_stack_need_preserved` bounds the finalized need.
        let reg_ok = match (inp.regcount, out.regcount) {
            (Some(in_r), Some(out_r)) => out_r >= in_r,
            (None, _) => true,
            (Some(_), None) => false,
        };
        let has_finalized_bound = out.min_stack_size.is_some() || out.max_stack_size.is_some();
        let max_ok = match (inp.max_stack_size, out.max_stack_size) {
            (None, _) | (Some(0), None) => true,
            (Some(in_m), Some(out_m)) => out_m >= in_m,
            (Some(_), None) => false,
        };
        let min_floor = inp
            .frame_size
            .unwrap_or(0)
            .max(inp.min_stack_size.unwrap_or(0));
        let min_ok = match (inp.min_stack_size, out.min_stack_size) {
            (Some(_), None) => false,
            (_, Some(min_s)) => min_s >= min_floor,
            (None, None) => out.max_stack_size.is_some_and(|max_s| max_s >= min_floor),
        };
        reg_ok && has_finalized_bound && max_ok && min_ok
    } else {
        inp.max_stack_size == out.max_stack_size
            && inp.regcount == out.regcount
            && inp.min_stack_size == out.min_stack_size
    }
}

/// Whether a kernel's stack need in its standalone module is one that Helios automatic stack
/// sizing accepts: a stack record with a static bound of at most `MAX_KERNEL_STACK_BYTES`.
fn helios_stack_need_admissible(need: Option<&Option<u64>>) -> bool {
    matches!(need, Some(&Some(bytes)) if bytes <= helios_core::runtime_core::MAX_KERNEL_STACK_BYTES)
}

/// Whether a linked cubin preserves the Helios stack analysis of one kernel. Helios automatic
/// stack sizing rejects a kernel without a stack record, with an unbounded call tree, or with a
/// bound above `MAX_KERNEL_STACK_BYTES`, so both the standalone and the linked need must be
/// bounded and the linked bound must not exceed that ceiling. The linked bound must equal the
/// standalone bound for finalized `ET_EXEC` inputs and must not be lower for `ET_REL` inputs whose
/// call-tree bounds the link finalizes.
fn helios_stack_need_preserved(
    input_e_type: u16,
    input: Option<&Option<u64>>,
    linked: Option<&Option<u64>>,
) -> bool {
    let (Some(&Some(before)), Some(&Some(after))) = (input, linked) else {
        return false;
    };
    let order_ok = if input_e_type == ET_EXEC {
        after == before
    } else {
        after >= before
    };
    order_ok && after <= helios_core::runtime_core::MAX_KERNEL_STACK_BYTES
}

/// Load-time `CUfunction` attributes that `helios::runtime_core` applies sequentially
/// without per-node recovery. Attribute `8` (`MAX_DYNAMIC_SHARED_SIZE_BYTES`) is raised
/// per graph node in `prepare_graphs`, while `[9, 14, 15]` (and any future attributes)
/// remain sticky on the shared `CUfunction` handle.
fn sticky_function_attributes(attributes: &[wire::FunctionAttribute]) -> Vec<(i32, i32)> {
    let mut sticky: Vec<(i32, i32)> = attributes
        .iter()
        .filter(|attr| attr.id != 8)
        .map(|attr| (attr.id, attr.value))
        .collect();
    sticky.sort_unstable();
    sticky
}

/// Parameter sizes and sticky load-time attributes of one exported function. Two modules can
/// serve the same symbol through one `CUfunction` only when these agree.
pub(crate) type FunctionSignature = (Vec<u64>, Vec<(i32, i32)>);

/// Function signatures of every symbol each module exports, and the modules that export one
/// symbol under two different signatures. Module deduplication and fat-cubin linking leave a
/// self-conflicting module standalone because one `CUfunction` cannot carry both signatures.
pub(crate) fn module_function_signatures(
    functions: &[wire::Function],
) -> (HashMap<&str, HashMap<String, FunctionSignature>>, HashSet<&str>) {
    let mut module_symbols: HashMap<&str, HashMap<String, FunctionSignature>> = HashMap::new();
    let mut self_conflicting: HashSet<&str> = HashSet::new();
    for function in functions {
        let sig = (
            function.parameter_sizes.clone(),
            sticky_function_attributes(&function.attributes),
        );
        let entry = module_symbols.entry(function.module.as_str()).or_default();
        if let Some(existing) = entry.get(&function.symbol) {
            if existing != &sig {
                self_conflicting.insert(function.module.as_str());
            }
        } else {
            entry.insert(function.symbol.clone(), sig);
        }
    }
    (module_symbols, self_conflicting)
}

/// Whether a linked kernel keeps the static shared memory of its standalone module.
///
/// A finalized `ET_EXEC` input's `.nv.shared.<fn>` size already includes
/// `.nv.reservedSmem.cap`, so the linked size must equal it. A relocatable `ET_REL` input's
/// section holds only the kernel's own static shared memory and is absent when the kernel
/// declares none; link finalization adds the linked image's `.nv.reservedSmem.cap` to each such
/// section, so the linked size must equal the input size plus `linked_cap`, and a kernel without
/// an input section must have none after linking.
fn shared_size_preserved(
    input_e_type: u16,
    linked_cap: u64,
    input: Option<&u64>,
    linked: Option<&u64>,
) -> bool {
    if input_e_type == ET_EXEC {
        return input == linked;
    }
    match input {
        None => linked.is_none(),
        Some(&size) => size.checked_add(linked_cap).is_some_and(|after| linked == Some(&after)),
    }
}

/// Static per-thread stack requirement of every kernel in one cubin as computed by Helios core
/// loading (`None` marks a kernel whose call tree is not statically bounded).
type HeliosStackNeeds = HashMap<String, Option<u64>>;

/// One discovered module admitted to fat-cubin linking.
struct ConsolidationCandidate {
    name: String,
    image: Arc<[u8]>,
    info: StatelessCubinInfo,
    required_symbols: BTreeSet<String>,
    stack_needs: HeliosStackNeeds,
}

/// Verify a debug-stripped linked cubin against the bucket it was linked from, returning the
/// first violated requirement.
///
/// Every bucket requires a finalized `ET_EXEC` image with the inputs' architecture and flags, no
/// module state or unresolved globals, a well-formed symbol table and `.nv.info`, no unbounded
/// stack sentinel, and a module the Helios stack analyzer accepts as a whole. Buckets of converted
/// `ET_EXEC` inputs additionally require an output free of `.nv.prototype` sections, stack frames,
/// and call edges. Every required kernel must keep its entry section, static shared memory
/// (`shared_size_preserved`), `.nv.info` frame/stack/register attributes, and Helios stack bound.
fn verify_fat_cubin(
    linked: &[u8],
    sm_arch: u32,
    input_e_type: u16,
    input_e_flags: u32,
    items: &[ConsolidationCandidate],
) -> Result<(), String> {
    let linked_info = inspect_for_consolidation(linked)
        .map_err(|error| format!("linked image is not a valid cubin: {error}"))?;
    let structural = [
        (linked_info.e_type != ET_EXEC, "linked image is not ET_EXEC"),
        (
            linked_info.e_flags != input_e_flags || linked_info.sm_arch != Some(sm_arch),
            "linked ELF flags differ from the inputs",
        ),
        (linked_info.has_undef_global_symbols, "linked image has unresolved globals"),
        (linked_info.is_stateful, "linked image carries module state"),
        (linked_info.has_malformed_nv_info, "linked image has malformed .nv.info"),
        (linked_info.has_invalid_symbol_layout, "linked image has an invalid symbol table"),
        (linked_info.has_unbounded_stack, "linked image has an unbounded stack sentinel"),
        (
            input_e_type == ET_EXEC && linked_info.has_cuda_prototype,
            "linked image has .nv.prototype",
        ),
        (
            input_e_type == ET_EXEC && linked_info.has_nonzero_stack_or_calls,
            "linked image has stack frames or call edges",
        ),
    ];
    if let Some(&(_, reason)) = structural.iter().find(|(failed, _)| *failed) {
        return Err(reason.to_owned());
    }
    let linked_stack = helios_core::runtime_core::cubin_kernel_stack_needs(linked)
        .map_err(|error| format!("Helios stack analysis rejects the linked image: {error}"))?;
    for item in items {
        for sym in &item.required_symbols {
            let input_shared = item.info.shared_section_sizes.get(sym);
            let linked_shared = linked_info.shared_section_sizes.get(sym);
            let failure = if !linked_info.defined_global_functions.contains(sym) {
                "is not defined".to_owned()
            } else if item.info.finalized_text_functions.contains(sym)
                && !linked_info.finalized_text_functions.contains(sym)
            {
                "lost its .text section".to_owned()
            } else if !shared_size_preserved(
                item.info.e_type,
                linked_info.reserved_smem_cap,
                input_shared,
                linked_shared,
            ) {
                format!("changed static shared memory from {input_shared:?} to {linked_shared:?}")
            } else if !nv_info_parity_matches(
                item.info.e_type,
                item.info.nv_info_attrs.get(sym),
                linked_info.nv_info_attrs.get(sym),
            ) {
                "changed .nv.info frame, stack, or register attributes".to_owned()
            } else if !helios_stack_need_preserved(
                item.info.e_type,
                item.stack_needs.get(sym),
                linked_stack.get(sym),
            ) {
                format!(
                    "changed its Helios stack bound from {:?} to {:?}",
                    item.stack_needs.get(sym),
                    linked_stack.get(sym)
                )
            } else {
                continue;
            };
            return Err(format!("kernel {sym} of {} {failure}", item.name));
        }
    }
    Ok(())
}

/// Link one bucket and return its verified, debug-stripped fat cubin, or the failure of every
/// candidate target architecture when conversion, linking, or verification fails for all of them.
///
/// Each target is verified inside the loop so a baseline link that succeeds with mismatched
/// e_flags (for example linking sm_120a inputs under sm_120) retries the accelerated target
/// before failing closed. Verification reads the debug-stripped bytes that export writes.
fn link_verified_fat_cubin(
    linker: &dyn CubinLinker,
    sm_arch: u32,
    input_e_type: u16,
    input_e_flags: u32,
    items: &[ConsolidationCandidate],
) -> Result<Vec<u8>, String> {
    // Admission already rejected every input `prepare_relocatable_cubin` refuses; an error here
    // leaves the bucket standalone.
    let prepared = items
        .iter()
        .map(|item| {
            Ok((
                format!("{}.cubin", item.name),
                prepare_relocatable_cubin(&item.image, &item.info)?,
            ))
        })
        .collect::<ExportResult<Vec<(String, Cow<'_, [u8]>)>>>()
        .map_err(|error| format!("input conversion failed: {error}"))?;
    let input_refs: Vec<(&str, &[u8])> = prepared
        .iter()
        .map(|(name, bytes)| (name.as_str(), bytes.as_ref()))
        .collect();
    let mut failures = Vec::new();
    for arch in target_arch_candidates_for_sm(sm_arch) {
        let attempt = linker
            .link_cubins(&arch, &input_refs)
            .and_then(|linked| strip_debug(&linked))
            .map_err(|error| error.to_string())
            .and_then(|cleaned| {
                verify_fat_cubin(&cleaned, sm_arch, input_e_type, input_e_flags, items)
                    .map(|()| cleaned)
            });
        match attempt {
            Ok(cleaned) => return Ok(cleaned),
            Err(reason) => failures.push(format!("{arch}: {reason}")),
        }
    }
    Err(failures.join("; "))
}

/// Consolidate auto-discovered stateless cubin modules into arch-matched, symbol-disjoint fat
/// cubins via `nvJitLink`.
///
/// Stateful modules (carrying `.nv.global*`, non-parameter `.nv.constant*`, `.bss*`, `.data*`,
/// texture/surface/sampler refs, or Mercury state sections) and explicit non-discovered modules
/// remain standalone. Modules link only with modules of the same architecture, ELF type, ELF
/// flags, and reserved shared-memory profile. A module the Helios stack analyzer rejects stays
/// standalone, and every fat cubin passes `verify_fat_cubin`, so consolidation never
/// turns kernels Helios loads into kernels it rejects. If linking or post-link verification fails
/// for a bucket, those modules remain standalone without failing export.
pub(crate) fn consolidate_stateless_modules(
    discovered: &[String],
    modules: &mut BTreeMap<String, Arc<[u8]>>,
    kernels: &mut [Kernel],
    functions: &mut [wire::Function],
    linker: &dyn CubinLinker,
) -> ExportResult<ConsolidationStats> {
    let (module_symbols, self_conflicting) = module_function_signatures(functions);

    // `(sm_arch, e_type, e_flags, reserved_smem_profile)`: converted `ET_EXEC` modules and
    // genuine `ET_REL` objects never share a bucket.
    type BucketKey = (u32, u16, u32, Vec<(String, u64, u64)>);
    let mut seen_discovered: BTreeSet<&str> = BTreeSet::new();
    let mut by_arch: BTreeMap<BucketKey, Vec<ConsolidationCandidate>> = BTreeMap::new();
    for name in discovered {
        if !seen_discovered.insert(name.as_str()) || self_conflicting.contains(name.as_str()) {
            continue;
        }
        let Some(image) = modules.get(name) else {
            continue;
        };
        if !image.starts_with(b"\x7fELF") {
            continue;
        }
        let Ok(info) = inspect_for_consolidation(image) else {
            continue;
        };
        let Some(sm_arch) = info.sm_arch else {
            continue;
        };
        if info.is_stateful
            || info.has_undef_global_symbols
            || !matches!(info.e_type, ET_REL | ET_EXEC)
            || info.defined_global_functions.is_empty()
            || info.has_malformed_nv_info
            || info.has_conflicting_nv_info()
            || info.has_invalid_symbol_layout
            || info.has_unbounded_stack
        {
            continue;
        }
        // `ET_EXEC` conversion subtracts `.nv.reservedSmem.cap` from every `.nv.shared.<fn>`
        // size, so a module with a smaller section stays standalone instead of failing its
        // whole bucket.
        if info.e_type == ET_EXEC
            && (info.is_pure_mercury
                || info.has_cuda_prototype
                || info.has_nonzero_stack_or_calls
                || info
                    .shared_section_headers
                    .iter()
                    .any(|&(_, size)| size < info.reserved_smem_cap))
        {
            continue;
        }
        let required_symbols: BTreeSet<String> = module_symbols
            .get(name.as_str())
            .map(|symbols| symbols.keys().cloned().collect())
            .unwrap_or_default();
        if required_symbols.is_empty()
            || !required_symbols
                .iter()
                .all(|sym| info.defined_global_functions.contains(sym))
        {
            continue;
        }
        if info.e_type == ET_EXEC
            && !required_symbols
                .iter()
                .all(|sym| info.finalized_text_functions.contains(sym))
        {
            continue;
        }
        // A module the Helios stack analyzer rejects as a whole stays standalone so its
        // rejection cannot extend to the kernels of a shared fat cubin.
        let Ok(stack_needs) = helios_core::runtime_core::cubin_kernel_stack_needs(image) else {
            continue;
        };
        // A module with a kernel that Helios automatic stack sizing rejects stays standalone
        // instead of failing post-link verification for its whole bucket.
        if !required_symbols
            .iter()
            .all(|sym| helios_stack_need_admissible(stack_needs.get(sym)))
        {
            continue;
        }
        by_arch
            .entry((
                sm_arch,
                info.e_type,
                info.e_flags,
                info.reserved_smem_profile.clone(),
            ))
            .or_default()
            .push(ConsolidationCandidate {
                name: name.clone(),
                image: Arc::clone(image),
                info,
                required_symbols,
                stack_needs,
            });
    }

    let mut stats = ConsolidationStats::default();
    let mut remap: HashMap<String, String> = HashMap::new();
    let mut new_fat_modules: Vec<(String, Arc<[u8]>)> = Vec::new();
    let mut consumed_modules: Vec<String> = Vec::new();
    let mut fat_counter = 0usize;

    for ((sm_arch, input_e_type, input_e_flags, _reserved_profile), mut candidates) in by_arch {
        candidates.sort_by(|a, b| a.name.cmp(&b.name));
        stats.eligible_modules += candidates.len();

        // Bin-pack into symbol-disjoint, size-bounded buckets.
        struct Bucket {
            items: Vec<ConsolidationCandidate>,
            symbols: HashSet<String>,
            input_bytes: usize,
        }
        let mut buckets: Vec<Bucket> = Vec::new();
        for candidate in candidates {
            let cand_bytes = candidate.image.len();
            let target = buckets.iter_mut().find(|bucket| {
                bucket.items.len() < MAX_MODULES_PER_FAT_CUBIN
                    && bucket.input_bytes.saturating_add(cand_bytes)
                        <= MAX_INPUT_BYTES_PER_FAT_CUBIN
                    && candidate
                        .info
                        .defined_global_symbols
                        .iter()
                        .all(|sym| !bucket.symbols.contains(sym))
            });
            if let Some(bucket) = target {
                bucket.input_bytes = bucket.input_bytes.saturating_add(cand_bytes);
                for sym in &candidate.info.defined_global_symbols {
                    bucket.symbols.insert(sym.clone());
                }
                bucket.items.push(candidate);
            } else {
                let symbols: HashSet<String> =
                    candidate.info.defined_global_symbols.iter().cloned().collect();
                buckets.push(Bucket {
                    input_bytes: cand_bytes,
                    symbols,
                    items: vec![candidate],
                });
            }
        }

        for bucket in buckets {
            if bucket.items.len() < MIN_MODULES_TO_LINK {
                stats.singleton_modules += bucket.items.len();
                continue;
            }
            let cleaned = match link_verified_fat_cubin(
                linker,
                sm_arch,
                input_e_type,
                input_e_flags,
                &bucket.items,
            ) {
                Ok(cleaned) => cleaned,
                Err(reason) => {
                    stats.fallback_modules += bucket.items.len();
                    stats.failed_buckets += 1;
                    stats
                        .first_failure
                        .get_or_insert_with(|| concise_failure(&reason));
                    continue;
                }
            };
            let mut fat_name = format!("fat-cubin-sm{sm_arch}-{fat_counter}");
            while modules.contains_key(&fat_name)
                || new_fat_modules.iter().any(|(n, _)| n == &fat_name)
            {
                fat_counter += 1;
                fat_name = format!("fat-cubin-sm{sm_arch}-{fat_counter}");
            }
            fat_counter += 1;
            stats.consolidated_modules += bucket.items.len();
            stats.fat_cubins += 1;
            for item in bucket.items {
                remap.insert(item.name.clone(), fat_name.clone());
                consumed_modules.push(item.name);
            }
            new_fat_modules.push((fat_name, Arc::from(cleaned)));
        }
    }

    if !remap.is_empty() {
        for name in consumed_modules {
            modules.remove(&name);
        }
        for (name, image) in new_fat_modules {
            modules.insert(name, image);
        }
        for kernel in kernels.iter_mut() {
            if let Some(target) = remap.get(&kernel.module) {
                kernel.module.clone_from(target);
            }
        }
        for function in functions.iter_mut() {
            if let Some(target) = remap.get(&function.module) {
                function.module.clone_from(target);
            }
        }
    }

    Ok(stats)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cubin() -> Vec<u8> {
        let names = b"\0.strtab\0.symtab\0.text.descriptive_kernel\0.shstrtab\0.nv.global\0.debug_info\0.nv.info.descriptive_kernel\0";
        let strings = b"\0/private/source/descriptive_kernel\0weight_layout\0__assertfail\0.nv.reservedSmem.offset0\0";
        let find =
            |data: &[u8], name: &[u8]| data.windows(name.len()).position(|w| w == name).unwrap();
        let mut symbols = vec![0; 24];
        for (name, kind, index, size) in [
            (b"/private/source".as_slice(), 4u8, 0xfff1u64, 0),
            (b"descriptive_kernel", 0x12, 3, 16),
            (b"weight_layout", 0x11, 5, 8),
            (b"__assertfail", 0x12, 0, 0),
            (b".nv.reservedSmem.offset0", 0x11, 5, 8),
        ] {
            let mut symbol = vec![0; 24];
            put(&mut symbol, 0, find(strings, name) as u64, 4);
            symbol[4] = kind;
            put(&mut symbol, 6, index, 2);
            put(&mut symbol, 16, size, 8);
            symbols.extend(symbol);
        }
        let entries = [
            (b"".as_slice(), 0, 0, vec![], 0, 0),
            (b".strtab", 3, 0, strings.to_vec(), 0, 0),
            (b".symtab", 2, 0, symbols, 1, 24),
            (b".text.descriptive_kernel", 1, 6, (0..16).collect(), 0, 0),
            (b".shstrtab", 3, 0, names.to_vec(), 0, 0),
            (b".nv.global", 1, 3, b"constant".to_vec(), 0, 0),
            (b".debug_info", 1, 0, b"/private/kernel.py\0".to_vec(), 0, 0),
            (
                b".nv.info.descriptive_kernel",
                0x70000000,
                0,
                b"cuda metadata".to_vec(),
                2,
                0,
            ),
        ];
        let mut image = vec![0; 64 + entries.len() * 64];
        image[..7].copy_from_slice(b"\x7fELF\x02\x01\x01");
        put(&mut image, 40, 64, 8);
        put(&mut image, 54, 56, 2);
        put(&mut image, 58, 64, 2);
        put(&mut image, 60, entries.len() as u64, 2);
        put(&mut image, 62, 4, 2);
        for (i, (name, kind, flags, data, link, stride)) in entries.iter().enumerate() {
            let p = 64 + i * 64;
            put(
                &mut image,
                p,
                if name.is_empty() {
                    0
                } else {
                    find(names, name) as u64
                },
                4,
            );
            put(&mut image, p + 4, *kind, 4);
            put(&mut image, p + 8, *flags, 8);
            let offset = image.len();
            put(&mut image, p + 24, offset as u64, 8);
            put(&mut image, p + 32, data.len() as u64, 8);
            put(&mut image, p + 40, *link, 4);
            put(&mut image, p + 56, *stride, 8);
            image.extend(data);
        }
        image
    }
    #[test]
    fn debug_stripping_preserves_executable_layout_and_symbol_names() {
        let original = cubin();
        let clean = strip_debug(&original).unwrap();
        for name in [b"descriptive_kernel".as_slice(), b"weight_layout"] {
            assert!(clean.windows(name.len()).any(|bytes| bytes == name));
        }
        assert_eq!(global_symbols(&clean).unwrap(), vec![".nv.reservedSmem.offset0", "weight_layout"]);
        let before = Elf::parse(&original).unwrap();
        let after = Elf::parse(&clean).unwrap();
        for i in [1, 2, 3, 4, 5, 7] {
            assert_eq!(before.contents(i).unwrap(), after.contents(i).unwrap());
            assert_eq!(before.sections[i].offset, after.sections[i].offset);
        }
        assert_eq!(after.sections[6].size, 0);
        assert!(clean[before.sections[6].offset..before.sections[6].offset + before.sections[6].size]
            .iter().all(|byte| *byte == 0));
    }
    #[test]
    fn debug_stripping_redacts_embedded_assertion_filenames() {
        let mut image = cubin();
        let symbol = image
            .windows(13)
            .position(|w| w == b"weight_layout")
            .unwrap();
        image[symbol..symbol + 13].copy_from_slice(b"assertFile_1\0");
        assert!(
            strip_debug(&image)
                .unwrap_err()
                .to_string()
                .contains("terminated string")
        );
        let start = Elf::parse(&image).unwrap().sections[5].offset;
        image[start..start + 8].copy_from_slice(b"/tmp/a\0\0");
        let clean = strip_debug(&image).unwrap();
        assert_eq!(&clean[start..start + 8], b"kernel\0\0");
    }

    #[test]
    fn assertion_source_redaction_preserves_size_and_termination() {
        for size in 1..20 {
            let mut source = vec![b'x'; size];
            source[size - 1] = 0;
            let clean = strip_global_source("assertFile_1", &source).unwrap();
            assert_eq!(clean.len(), size);
            assert_eq!(*clean.last().unwrap(), 0);
            assert!(clean.starts_with(&b"kernel"[..6.min(size - 1)]));
        }
        assert!(strip_global_source("assertFile_1", b"unterminated").is_err());
        assert_eq!(
            strip_global_source("other", b"/private/file").unwrap(),
            b"/private/file"
        );
    }

    #[derive(Default)]
    struct FixtureOptions {
        use_externs_attr: bool,
        extra_section: Option<(Vec<u8>, u32, u64, u32, u32, u64, u64, Vec<u8>)>,
        extra_callgraph_pair: Option<(u32, u32)>,
        corrupt_live_info: bool,
        rw_nobits_align: Option<u64>,
    }

    fn multi_kernel_cubin_with(opts: FixtureOptions) -> Vec<u8> {
        let mut shstr = vec![0u8];
        let mut add_sh = |s: &[u8]| -> u32 {
            let off = shstr.len() as u32;
            shstr.extend_from_slice(s);
            shstr.push(0);
            off
        };
        let mut strtab = vec![0u8];
        let mut add_st = |s: &[u8]| -> u32 {
            let off = strtab.len() as u32;
            strtab.extend_from_slice(s);
            strtab.push(0);
            off
        };

        // Section indices:
        // 0: NULL
        // 1: .shstrtab
        // 2: .strtab
        // 3: .symtab
        // 4: .nv.info (global)
        // 5: .nv.callgraph
        // 6: .nv.info.live_kernel (info=10)
        // 7: .nv.info.helper_fn (info=11)
        // 8: .nv.info.dead_kernel (info=12)
        // 9: .nv.constant0.live_kernel (info=10)
        // 10: .text.live_kernel
        // 11: .text.helper_fn
        // 12: .text.dead_kernel
        // 13: .nv.constant0.dead_kernel (info=12)
        // 14: .nv.global (RW)
        // 15: .debug_info
        // 16: optional extra section
        let sym_live = add_st(b"live_kernel");
        let sym_helper = add_st(b"helper_fn");
        let sym_dead = add_st(b"dead_kernel");
        let sym_glob = add_st(b"shared_lut");

        let mut symtab = vec![0u8; 24]; // sym 0 = NULL
        for (name_off, info, shndx, sz) in [
            (sym_live, 0x12u8, 10u16, 64u64),   // sym 1
            (sym_helper, 0x12u8, 11u16, 32u64), // sym 2
            (sym_dead, 0x12u8, 12u16, 4096u64), // sym 3
            (sym_glob, 0x11u8, 14u16, 16u64),   // sym 4
        ] {
            let mut e = [0u8; 24];
            put(&mut e, 0, name_off as u64, 4);
            e[4] = info;
            put(&mut e, 6, shndx as u64, 2);
            put(&mut e, 16, sz, 8);
            symtab.extend_from_slice(&e);
        }

        // Global .nv.info with EIATTR_REGCOUNT (0x2f) for sym 1 (live) and sym 3 (dead).
        let mut global_info = Vec::new();
        for (sym_i, regs) in [(1u32, 32u32), (3u32, 64u32)] {
            global_info.extend_from_slice(&[4, 0x2f, 8, 0]);
            global_info.extend_from_slice(&sym_i.to_le_bytes());
            global_info.extend_from_slice(&regs.to_le_bytes());
        }

        // Either wire live_kernel -> helper_fn through .nv.callgraph OR through EIATTR_EXTERNS (0x0f).
        let mut callgraph = Vec::new();
        if !opts.use_externs_attr {
            callgraph.extend_from_slice(&1u32.to_le_bytes());
            callgraph.extend_from_slice(&2u32.to_le_bytes());
        }
        // Dead edge: dead_kernel -> dead_kernel
        callgraph.extend_from_slice(&3u32.to_le_bytes());
        callgraph.extend_from_slice(&3u32.to_le_bytes());
        // Direct-call sentinel entry
        callgraph.extend_from_slice(&0u32.to_le_bytes());
        callgraph.extend_from_slice(&0xffff_ffffu32.to_le_bytes());
        if let Some((a, b)) = opts.extra_callgraph_pair {
            callgraph.extend_from_slice(&a.to_le_bytes());
            callgraph.extend_from_slice(&b.to_le_bytes());
        }

        let mut live_info = Vec::new();
        if opts.corrupt_live_info {
            // Unrecognized EIFMT byte placed before EIATTR_EXTERNS.
            live_info.extend_from_slice(&[0x99, 0x01, 0x00, 0x00]);
        }
        if opts.use_externs_attr {
            live_info.extend_from_slice(&[4, 0x0f, 4, 0]);
            live_info.extend_from_slice(&2u32.to_le_bytes());
        } else {
            live_info.extend_from_slice(&[3, 0x19, 0x10, 0]);
        }

        let mut name_offs = vec![
            0,
            add_sh(b".shstrtab"),
            add_sh(b".strtab"),
            add_sh(b".symtab"),
            add_sh(b".nv.info"),
            add_sh(b".nv.callgraph"),
            add_sh(b".nv.info.live_kernel"),
            add_sh(b".nv.info.helper_fn"),
            add_sh(b".nv.info.dead_kernel"),
            add_sh(b".nv.constant0.live_kernel"),
            add_sh(b".text.live_kernel"),
            add_sh(b".text.helper_fn"),
            add_sh(b".text.dead_kernel"),
            add_sh(b".nv.constant0.dead_kernel"),
            add_sh(b".nv.global"),
            add_sh(b".debug_info"),
        ];

        let (rw_kind, rw_align, rw_payload) = match opts.rw_nobits_align {
            Some(align) => (SHT_NOBITS, align, vec![]),
            None => (1u32, 8u64, vec![0x55; 16]),
        };

        let mut payloads: Vec<Vec<u8>> = vec![
            vec![],
            shstr,
            strtab,
            symtab,
            global_info,
            callgraph,
            live_info,
            vec![3, 0x19, 0x08, 0],
            vec![3, 0x19, 0x20, 0],
            vec![0xaa; 64],
            vec![0x11; 64],
            vec![0x22; 32],
            vec![0xdd; 4096],
            vec![0xcc; 256],
            rw_payload,
            b"/tmp/private.cu\0".to_vec(),
        ];

        // (kind, flags, link, info, align, stride, explicit_size)
        let mut meta: Vec<(u32, u64, u32, u32, u64, u64, Option<u64>)> = vec![
            (0, 0, 0, 0, 0, 0, None),
            (SHT_STRTAB, 0, 0, 0, 1, 0, None),
            (SHT_STRTAB, 0, 0, 0, 1, 0, None),
            (SHT_SYMTAB, 0, 2, 1, 8, 24, None),
            (SHT_CUDA_INFO, 0, 3, 0, 4, 0, None),
            (SHT_CUDA_CALLGRAPH, 0, 3, 0, 4, 0, None),
            (SHT_CUDA_INFO, 0, 3, 10, 4, 0, None),
            (SHT_CUDA_INFO, SHF_INFO_LINK, 3, 11, 4, 0, None),
            (SHT_CUDA_INFO, 0, 3, 12, 4, 0, None),
            (1, SHF_ALLOC, 0, 10, 4, 0, None),
            (1, SHF_ALLOC | 4, 3, (32 << 24) | 1, 128, 0, None),
            (1, SHF_ALLOC | 4, 3, (16 << 24) | 2, 128, 0, None),
            (1, SHF_ALLOC | 4, 3, (64 << 24) | 3, 128, 0, None),
            (1, SHF_ALLOC, 0, 12, 4, 0, None),
            (
                rw_kind,
                SHF_ALLOC | SHF_WRITE,
                0,
                0,
                rw_align,
                0,
                opts.rw_nobits_align.map(|_| 16),
            ),
            (1, 0, 0, 0, 1, 0, None),
        ];

        if let Some((ename, kind, flags, link, info, align, stride, data)) = opts.extra_section {
            let off = payloads[1].len() as u32;
            payloads[1].extend_from_slice(&ename);
            payloads[1].push(0);
            name_offs.push(off);
            let explicit_size = (kind == SHT_NOBITS).then_some(32);
            payloads.push(if kind == SHT_NOBITS { vec![] } else { data });
            meta.push((kind, flags, link, info, align, stride, explicit_size));
        }

        let sec_count = meta.len();
        let mut image = vec![0u8; 64];
        let mut offsets = vec![0usize; sec_count];
        for i in 1..sec_count {
            let align = meta[i].4.max(1) as usize;
            if meta[i].0 == SHT_NOBITS {
                offsets[i] = image.len().next_multiple_of(align);
                continue;
            }
            pad_to(&mut image, align);
            offsets[i] = image.len();
            image.extend_from_slice(&payloads[i]);
        }
        pad_to(&mut image, 8);
        let shoff = image.len();
        for i in 0..sec_count {
            let mut sh = [0u8; 64];
            let sz = meta[i].6.unwrap_or(payloads[i].len() as u64);
            put(&mut sh, 0, name_offs[i] as u64, 4);
            put(&mut sh, 4, meta[i].0 as u64, 4);
            put(&mut sh, 8, meta[i].1, 8);
            put(&mut sh, 24, offsets[i] as u64, 8);
            put(&mut sh, 32, sz, 8);
            put(&mut sh, 40, meta[i].2 as u64, 4);
            put(&mut sh, 44, meta[i].3 as u64, 4);
            put(&mut sh, 48, meta[i].4, 8);
            put(&mut sh, 56, meta[i].5, 8);
            image.extend_from_slice(&sh);
        }
        pad_to(&mut image, 8);
        let phoff = image.len();
        let rw_filesz = if opts.rw_nobits_align.is_some() { 0 } else { 16 };
        for (p_type, p_flags, off, filesz, memsz) in [
            (PT_PHDR, 5u32, phoff, 4 * 56, 4 * 56),
            (PT_LOAD, 5, offsets[9], offsets[14] - offsets[9], offsets[14] - offsets[9]),
            (PT_LOAD, 6, offsets[14], rw_filesz, 16),
            (PT_LOAD, 5, phoff, 4 * 56, 4 * 56),
        ] {
            let mut ph = [0u8; 56];
            put(&mut ph, 0, p_type as u64, 4);
            put(&mut ph, 4, p_flags as u64, 4);
            put(&mut ph, 8, off as u64, 8);
            put(&mut ph, 32, filesz as u64, 8);
            put(&mut ph, 40, memsz as u64, 8);
            put(&mut ph, 48, 8, 8);
            image.extend_from_slice(&ph);
        }
        image[..7].copy_from_slice(b"\x7fELF\x02\x01\x01");
        put(&mut image, 18, EM_CUDA, 2);
        put(&mut image, 32, phoff as u64, 8);
        put(&mut image, 40, shoff as u64, 8);
        put(&mut image, 54, 56, 2);
        put(&mut image, 56, 4, 2);
        put(&mut image, 58, 64, 2);
        put(&mut image, 60, sec_count as u64, 2);
        put(&mut image, 62, 1, 2);
        image
    }

    fn multi_kernel_cubin(use_externs_attr: bool) -> Vec<u8> {
        multi_kernel_cubin_with(FixtureOptions {
            use_externs_attr,
            ..Default::default()
        })
    }

    #[test]
    fn pruning_removes_dead_kernels_and_keeps_callees_and_globals() {
        for use_externs in [false, true] {
            let original = multi_kernel_cubin(use_externs);
            let keep = BTreeSet::from(["live_kernel"]);
            let pruned = strip_and_prune(&original, &keep).unwrap();
            assert!(pruned.len() < original.len() - 4000);
            assert!(!pruned.windows(11).any(|w| w == b"dead_kernel"));
            assert!(!pruned.windows(11).any(|w| w == b".debug_info"));

            let elf = Elf::parse(&pruned).unwrap();
            let names: BTreeSet<String> = elf
                .sections
                .iter()
                .map(|s| {
                    std::str::from_utf8(elf.string(elf.names, s.name).unwrap())
                        .unwrap()
                        .to_owned()
                })
                .collect();
            assert!(names.contains(".text.live_kernel"));
            assert!(names.contains(".text.helper_fn"));
            assert!(names.contains(".nv.info.live_kernel"));
            assert!(names.contains(".nv.constant0.live_kernel"));
            assert!(names.contains(".nv.global"));
            assert!(!names.contains(".text.dead_kernel"));
            assert!(!names.contains(".nv.info.dead_kernel"));
            assert!(!names.contains(".nv.constant0.dead_kernel"));

            // Verify live companion sh_info remapped to the new .text.live_kernel section index.
            let live_text_si = elf
                .sections
                .iter()
                .position(|s| elf.string(elf.names, s.name).unwrap() == b".text.live_kernel")
                .unwrap();
            let live_c0_si = elf
                .sections
                .iter()
                .position(|s| {
                    elf.string(elf.names, s.name).unwrap() == b".nv.constant0.live_kernel"
                })
                .unwrap();
            assert_eq!(elf.sections[live_c0_si].info as usize, live_text_si);

            // Verify RX PT_LOAD aligns to .text.* alignment so (sh_offset - p_offset) % sh_align == 0.
            let phoff = number(&pruned, 32, 8).unwrap() as usize;
            let rx_off = number(&pruned, phoff + 56 + 8, 8).unwrap() as usize;
            let rx_align = number(&pruned, phoff + 56 + 48, 8).unwrap() as usize;
            assert_eq!(rx_align, 128);
            assert_eq!(rx_off % 128, 0);
            assert_eq!((elf.sections[live_text_si].offset - rx_off) % 128, 0);

            // Global .nv.info keeps sym 1 (live) and drops sym 3 (dead).
            let ginfo_si = elf
                .sections
                .iter()
                .position(|s| elf.string(elf.names, s.name).unwrap() == b".nv.info")
                .unwrap();
            assert_eq!(elf.contents(ginfo_si).unwrap().len(), 12);
            // Global symbol remains intact and discoverable.
            assert_eq!(global_symbols(&pruned).unwrap(), vec!["shared_lut"]);
        }
    }

    #[test]
    fn pruning_preserves_debug_prefixed_kernel_sections() {
        let mut image = multi_kernel_cubin_with(FixtureOptions {
            use_externs_attr: true,
            extra_section: Some((
                b".rela.debug_info".to_vec(),
                SHT_RELA,
                0,
                3,
                15,
                8,
                24,
                vec![0; 24],
            )),
            ..Default::default()
        });
        // Rename the live symbol and its sections without shifting string table offsets.
        for entry in image.split_mut(|&byte| byte == 0) {
            if entry.ends_with(b"live_kernel") {
                let start = entry.len() - b"live_kernel".len();
                entry[start..].copy_from_slice(b"debug_tiles");
            }
        }

        let clean = strip_debug(&image).unwrap();
        let stripped = Elf::parse(&clean).unwrap();
        assert_eq!(stripped.sections[15].size, 0);
        assert_eq!(stripped.sections[16].size, 0);

        let pruned = strip_and_prune(&image, &BTreeSet::from(["debug_tiles"])).unwrap();
        let elf = Elf::parse(&pruned).unwrap();
        let contents = |name: &[u8]| {
            elf.sections
                .iter()
                .position(|s| elf.string(elf.names, s.name).unwrap() == name)
                .map(|i| elf.contents(i).unwrap())
        };
        assert_eq!(contents(b".text.debug_tiles").unwrap(), &[0x11; 64]);
        assert_eq!(contents(b".nv.constant0.debug_tiles").unwrap(), &[0xaa; 64]);
        // Only the kernel's .nv.info entry references this helper.
        assert_eq!(contents(b".text.helper_fn").unwrap(), &[0x22; 32]);
        assert!(contents(b".text.dead_kernel").is_none());
        assert!(contents(b".debug_info").is_none());
    }

    #[test]
    fn pruning_preserves_standalone_and_no_phdr_modules() {
        let original = multi_kernel_cubin(false);
        let standalone = strip_and_prune(&original, &BTreeSet::new()).unwrap();
        assert_eq!(standalone, strip_debug(&original).unwrap());

        let no_phdr = cubin();
        let kept = strip_and_prune(&no_phdr, &BTreeSet::from(["descriptive_kernel"])).unwrap();
        assert_eq!(kept, strip_debug(&no_phdr).unwrap());
    }

    #[test]
    fn pruning_falls_back_on_mercury_sections_and_unrecognized_sh_info() {
        let keep = BTreeSet::from(["live_kernel"]);

        let mercury = multi_kernel_cubin_with(FixtureOptions {
            extra_section: Some((
                b".nv.merc.symtab".to_vec(),
                SHT_CUDA_MERC_SYMTAB,
                SHF_CUDA_MERCURY,
                2,
                1,
                8,
                24,
                vec![0u8; 24],
            )),
            ..Default::default()
        });
        assert_eq!(
            strip_and_prune(&mercury, &keep).unwrap(),
            strip_debug(&mercury).unwrap()
        );

        let unrecognized_info = multi_kernel_cubin_with(FixtureOptions {
            extra_section: Some((
                b".nv.custom_meta".to_vec(),
                1,
                0,
                0,
                10,
                4,
                0,
                vec![0u8; 8],
            )),
            ..Default::default()
        });
        assert_eq!(
            strip_and_prune(&unrecognized_info, &keep).unwrap(),
            strip_debug(&unrecognized_info).unwrap()
        );
    }

    #[test]
    fn pruning_falls_back_on_callgraph_proto_icall_and_prototype_sections() {
        let keep = BTreeSet::from(["live_kernel"]);

        for sentinel in [0xffff_fffe, 0xffff_fffd] {
            let image = multi_kernel_cubin_with(FixtureOptions {
                extra_callgraph_pair: Some((0, sentinel)),
                ..Default::default()
            });
            assert_eq!(
                strip_and_prune(&image, &keep).unwrap(),
                strip_debug(&image).unwrap()
            );
        }

        let prototype = multi_kernel_cubin_with(FixtureOptions {
            extra_section: Some((
                b".nv.prototype".to_vec(),
                SHT_CUDA_PROTOTYPE,
                0,
                3,
                0,
                4,
                0,
                vec![1, 0, 0, 0, 1, 0, 0, 0],
            )),
            ..Default::default()
        });
        assert_eq!(
            strip_and_prune(&prototype, &keep).unwrap(),
            strip_debug(&prototype).unwrap()
        );
    }

    #[test]
    fn pruning_falls_back_on_malformed_nvinfo_and_rx_nobits() {
        let keep = BTreeSet::from(["live_kernel"]);

        let bad_nvinfo = multi_kernel_cubin_with(FixtureOptions {
            use_externs_attr: true,
            corrupt_live_info: true,
            ..Default::default()
        });
        assert_eq!(
            strip_and_prune(&bad_nvinfo, &keep).unwrap(),
            strip_debug(&bad_nvinfo).unwrap()
        );

        let rx_nobits = multi_kernel_cubin_with(FixtureOptions {
            extra_section: Some((
                b".nv.ro_nobits".to_vec(),
                SHT_NOBITS,
                SHF_ALLOC,
                0,
                0,
                16,
                0,
                vec![],
            )),
            ..Default::default()
        });
        assert_eq!(
            strip_and_prune(&rx_nobits, &keep).unwrap(),
            strip_debug(&rx_nobits).unwrap()
        );
    }

    #[test]
    fn pruning_aligns_rw_nobits_segment_without_overlapping_shdr() {
        let original = multi_kernel_cubin_with(FixtureOptions {
            rw_nobits_align: Some(128),
            ..Default::default()
        });
        let pruned = strip_and_prune(&original, &BTreeSet::from(["live_kernel"])).unwrap();
        let elf = Elf::parse(&pruned).unwrap();
        let shoff = number(&pruned, 40, 8).unwrap() as usize;
        let phoff = number(&pruned, 32, 8).unwrap() as usize;
        let rw_off = number(&pruned, phoff + 2 * 56 + 8, 8).unwrap() as usize;
        let rw_filesz = number(&pruned, phoff + 2 * 56 + 32, 8).unwrap() as usize;
        let rw_memsz = number(&pruned, phoff + 2 * 56 + 40, 8).unwrap() as usize;
        let rw_align = number(&pruned, phoff + 2 * 56 + 48, 8).unwrap() as usize;
        assert_eq!(rw_filesz, 0);
        assert_eq!(rw_memsz, 16);
        assert_eq!(rw_align, 128);
        assert_eq!(rw_off % 128, 0);
        let global_si = elf
            .sections
            .iter()
            .position(|s| elf.string(elf.names, s.name).unwrap() == b".nv.global")
            .unwrap();
        assert_eq!(elf.sections[global_si].offset, rw_off);
        assert!(elf.sections[global_si].offset <= shoff);
    }

    #[test]
    fn validate_pruned_cubin_rejects_corrupted_cross_references() {
        let pruned =
            strip_and_prune(&multi_kernel_cubin(false), &BTreeSet::from(["live_kernel"])).unwrap();
        validate_pruned_cubin(&pruned).unwrap();

        let shoff = number(&pruned, 40, 8).unwrap() as usize;
        let mut bad_link = pruned.clone();
        // Corrupt section 1's sh_link to point past e_shnum.
        put(&mut bad_link, shoff + 64 + 40, 999, 4);
        assert!(validate_pruned_cubin(&bad_link).is_err());

        let phoff = number(&pruned, 32, 8).unwrap() as usize;
        let mut bad_ph = pruned.clone();
        let bad_filesz = (bad_ph.len() + 64) as u64;
        // Corrupt RX PT_LOAD p_filesz past image end.
        put(&mut bad_ph, phoff + 56 + 32, bad_filesz, 8);
        assert!(validate_pruned_cubin(&bad_ph).is_err());
    }

    fn state_fixture_cubin(
        extra_sections: &[(&[u8], u32, u64, usize, Vec<u8>)],
        symtab_kind: u32,
        symbols: &[(&[u8], u8, u16, u64)],
    ) -> Vec<u8> {
        let mut shstr = vec![0u8];
        let mut add_sh = |name: &[u8]| -> u32 {
            let off = shstr.len() as u32;
            shstr.extend_from_slice(name);
            shstr.push(0);
            off
        };
        let mut strtab = vec![0u8];
        let mut add_str = |name: &[u8]| -> u32 {
            let off = strtab.len() as u32;
            strtab.extend_from_slice(name);
            strtab.push(0);
            off
        };

        let mut symbytes = vec![0u8; 24];
        for &(name, info, shndx, size) in symbols {
            let mut sym = vec![0u8; 24];
            put(&mut sym, 0, add_str(name) as u64, 4);
            sym[4] = info;
            put(&mut sym, 6, shndx as u64, 2);
            put(&mut sym, 16, size, 8);
            symbytes.extend_from_slice(&sym);
        }

        // Section layout:
        // 0: NULL
        // 1: .shstrtab
        // 2: .strtab
        // 3: symtab (.symtab or .nv.merc.symtab)
        // 4: .text.kern
        // 5..: extra_sections
        let symtab_name: &[u8] = if symtab_kind == SHT_CUDA_MERC_SYMTAB {
            b".nv.merc.symtab"
        } else {
            b".symtab"
        };
        let mut defs: Vec<(u32, u32, u64, usize, u32, u64, Vec<u8>)> = vec![
            (0, 0, 0, 0, 0, 0, vec![]),
            (add_sh(b".shstrtab"), SHT_STRTAB, 0, 0, 0, 0, vec![]),
            (add_sh(b".strtab"), SHT_STRTAB, 0, strtab.len(), 0, 0, strtab),
            (add_sh(symtab_name), symtab_kind, 0, symbytes.len(), 2, 24, symbytes),
            (add_sh(b".text.kern"), 1, SHF_ALLOC | 4, 16, 0, 0, vec![0x11; 16]),
        ];
        for (name, kind, flags, size, data) in extra_sections {
            defs.push((add_sh(name), *kind, *flags, *size, 0, 0, data.clone()));
        }
        defs[1].3 = shstr.len();
        defs[1].6 = shstr;

        let mut image = vec![0u8; 64];
        image[..7].copy_from_slice(b"\x7fELF\x02\x01\x01");
        let mut offsets = Vec::with_capacity(defs.len());
        for (_, kind, _, _, _, _, data) in &defs {
            if *kind == SHT_NOBITS || data.is_empty() {
                offsets.push(image.len());
            } else {
                let off = image.len();
                image.extend_from_slice(data);
                offsets.push(off);
            }
        }
        let shoff = image.len();
        for (i, (name_off, kind, flags, size, link, stride, _)) in defs.iter().enumerate() {
            let mut sh = vec![0u8; 64];
            put(&mut sh, 0, *name_off as u64, 4);
            put(&mut sh, 4, *kind as u64, 4);
            put(&mut sh, 8, *flags, 8);
            put(&mut sh, 24, if i == 0 { 0 } else { offsets[i] as u64 }, 8);
            put(&mut sh, 32, *size as u64, 8);
            put(&mut sh, 40, *link as u64, 4);
            put(&mut sh, 56, *stride, 8);
            image.extend_from_slice(&sh);
        }
        put(&mut image, 40, shoff as u64, 8);
        put(&mut image, 58, 64, 2);
        put(&mut image, 60, defs.len() as u64, 2);
        put(&mut image, 62, 1, 2);
        image
    }

    #[test]
    fn stripping_preserves_debug_prefixed_kernel_sections_in_mercury() {
        let image = state_fixture_cubin(
            &[
                (
                    b".nv.capmerc.text.debug_tiles",
                    1,
                    SHF_CUDA_MERCURY,
                    16,
                    vec![1; 16],
                ),
                (b".nv_debug_line_sass", 1, 0, 8, vec![2; 8]),
                (b".zdebug_line", 1, 0, 8, vec![3; 8]),
                (b".nv.merc.debug_info", 1, SHF_CUDA_MERCURY, 8, vec![4; 8]),
            ],
            SHT_CUDA_MERC_SYMTAB,
            &[(b"debug_tiles", 0x12, 5, 16)],
        );
        let clean = strip_debug(&image).unwrap();
        let elf = Elf::parse(&clean).unwrap();
        assert_eq!(elf.contents(5).unwrap(), &[1; 16]);
        for section in &elf.sections[6..] {
            assert_eq!(section.size, 0);
        }
    }

    #[test]
    fn has_module_state_sections_classifies_stateless_and_stateful_elf_fixtures() {
        // Stateless cubin including per-kernel parameter bank and SM120 Mercury metadata.
        let stateless = state_fixture_cubin(
            &[
                (b".nv.constant0.kern", 1, SHF_ALLOC, 64, vec![0; 64]),
                (b".nv.info.kern", SHT_CUDA_INFO, 0, 16, vec![0; 16]),
                (b".nv.shared.kern", SHT_NOBITS, SHF_ALLOC | SHF_WRITE, 1024, vec![]),
                (b".nv.capmerc.text.kern", 1, SHF_CUDA_MERCURY, 32, vec![0; 32]),
                (b".nv.merc.nv.info.kern", SHT_CUDA_MERC_START, SHF_CUDA_MERCURY, 16, vec![0; 16]),
                (b".nv.merc.nv.constant0.kern", 1, SHF_CUDA_MERCURY, 32, vec![0; 32]),
                (b".debug_info", 1, 0, 12, vec![0; 12]),
                // Zero-sized state section with no symbols is empty and stateless.
                (b".nv.global", SHT_NOBITS, SHF_ALLOC | SHF_WRITE, 0, vec![]),
            ],
            SHT_SYMTAB,
            &[(b"kern", 0x12, 4, 16)],
        );
        assert!(!has_module_state_sections(&stateless).unwrap());
        let (globals, has_state) = inspect_module_state(&stateless).unwrap();
        assert!(globals.is_empty());
        assert!(!has_state);

        // Every module-level state section family must trigger detection (including SHT_NOBITS and Mercury).
        for &(name, kind) in &[
            (b".nv.global".as_slice(), SHT_NOBITS),
            (b".nv.global.init".as_slice(), 1u32),
            (b".nv.texref".as_slice(), 1u32),
            (b".nv.surfref".as_slice(), 1u32),
            (b".nv.samplerref".as_slice(), 1u32),
            (b".nv.constant0".as_slice(), 1u32),
            (b".nv.constant2.kern".as_slice(), 1u32),
            (b".nv.constant3".as_slice(), 1u32),
            (b".nv.constant4".as_slice(), 1u32),
            (b".bss".as_slice(), SHT_NOBITS),
            (b".bss.state".as_slice(), SHT_NOBITS),
            (b".data".as_slice(), 1u32),
            (b".data.state".as_slice(), 1u32),
            (b".nv.merc.nv.global".as_slice(), SHT_NOBITS),
            (b".nv.merc.global".as_slice(), 1u32),
            (b".nv.merc.nv.constant4".as_slice(), 1u32),
            (b".nv.capmerc.nv.global".as_slice(), 1u32),
        ] {
            let data = if kind == SHT_NOBITS { vec![] } else { vec![1u8; 8] };
            let img = state_fixture_cubin(
                &[(name, kind, SHF_ALLOC | SHF_WRITE, 8, data)],
                SHT_SYMTAB,
                &[(b"kern", 0x12, 4, 16)],
            );
            assert!(
                has_module_state_sections(&img).unwrap(),
                "expected state detection for {}",
                String::from_utf8_lossy(name)
            );
        }

        // Standard and SHT_CUDA_MERC_SYMTAB object symbols referencing a zero-size state section
        // must still be caught via the symbol table pass, while non-object / zero-size / param-bank
        // symbols must not false-positive.
        for symtab_kind in [SHT_SYMTAB, SHT_CUDA_MERC_SYMTAB] {
            let with_obj = state_fixture_cubin(
                &[(b".nv.merc.nv.global", SHT_NOBITS, SHF_ALLOC | SHF_WRITE, 0, vec![])],
                symtab_kind,
                &[(b"state_sym", 0x11, 5, 8)],
            );
            assert!(
                has_module_state_sections(&with_obj).unwrap(),
                "expected symbol-pass detection for symtab_kind={symtab_kind:#x}"
            );

            let zero_size_obj = state_fixture_cubin(
                &[(b".nv.merc.nv.global", SHT_NOBITS, SHF_ALLOC | SHF_WRITE, 0, vec![])],
                symtab_kind,
                &[(b"empty_sym", 0x11, 5, 0)],
            );
            assert!(!has_module_state_sections(&zero_size_obj).unwrap());

            let func_sym = state_fixture_cubin(
                &[(b".nv.merc.nv.global", SHT_NOBITS, SHF_ALLOC | SHF_WRITE, 0, vec![])],
                symtab_kind,
                &[(b"not_object", 0x12, 5, 8)],
            );
            assert!(!has_module_state_sections(&func_sym).unwrap());

            let param_bank_obj = state_fixture_cubin(
                &[(b".nv.constant0.kern", 1, SHF_ALLOC, 32, vec![0; 32])],
                symtab_kind,
                &[(b"param_entry", 0x11, 5, 8)],
            );
            assert!(!has_module_state_sections(&param_bank_obj).unwrap());
        }

        assert!(has_module_state_sections(b"not-an-elf").is_err());
    }

    /// Build a minimal EM_CUDA ELF64 cubin with configurable e_type, e_flags, extra sections,
    /// and global FUNC symbols for deterministic consolidation unit tests.
    fn consolidation_fixture_cubin(
        e_type: u16,
        sm_arch: u32,
        extra_sections: &[(&[u8], u32, u64, usize, Vec<u8>)],
        func_symbols: &[&str],
    ) -> Vec<u8> {
        let mut shstrtab = vec![0u8];
        let mut add_shstr = |s: &[u8]| -> u32 {
            let off = shstrtab.len() as u32;
            shstrtab.extend_from_slice(s);
            shstrtab.push(0);
            off
        };
        let mut strtab = vec![0u8];
        let mut add_str = |s: &[u8]| -> u32 {
            let off = strtab.len() as u32;
            strtab.extend_from_slice(s);
            strtab.push(0);
            off
        };

        let sh_shstrtab = add_shstr(b".shstrtab");
        let sh_strtab = add_shstr(b".strtab");
        let sh_symtab = add_shstr(b".symtab");
        let sh_nvinfo = add_shstr(b".nv.info");
        let mut text_sections: Vec<(u32, u32, usize)> = Vec::new();
        for &sym in func_symbols {
            let sec_name = format!(".text.{sym}");
            let name_off = add_shstr(sec_name.as_bytes());
            let sym_off = add_str(sym.as_bytes());
            text_sections.push((name_off, sym_off, 16));
        }
        let mut extra_name_offs = Vec::new();
        for &(name, _, _, _, _) in extra_sections {
            extra_name_offs.push(add_shstr(name));
        }

        // Section indices: 0=null, 1=.shstrtab, 2=.strtab, 3=.symtab, 4..=4+funcs-1=.text.*,
        // 4+funcs=.nv.info, rest=extra. Every function gets a zero minimum stack record so Helios
        // stack analysis bounds it at 0 bytes.
        let mut symtab = vec![0u8; 24];
        let mut nvinfo = Vec::new();
        for (idx, &(_, sym_off, size)) in text_sections.iter().enumerate() {
            nvinfo.extend_from_slice(&[4, EIATTR_MIN_STACK_SIZE, 8, 0]);
            nvinfo.extend_from_slice(&(1 + idx as u32).to_le_bytes());
            nvinfo.extend_from_slice(&0u32.to_le_bytes());
            let mut sym = vec![0u8; 24];
            put(&mut sym, 0, u64::from(sym_off), 4);
            sym[4] = (STB_GLOBAL << 4) | STT_FUNC;
            put(&mut sym, 6, (4 + idx) as u64, 2);
            put(&mut sym, 16, size as u64, 8);
            symtab.extend_from_slice(&sym);
        }

        let mut image = vec![0u8; 64];
        image[..6].copy_from_slice(b"\x7fELF\x02\x01");
        image[6] = 1;
        image[8] = 8; // CUDA 12/13 ABI version
        put(&mut image, 16, u64::from(e_type), 2);
        put(&mut image, 18, EM_CUDA, 2);
        put(&mut image, 20, 1, 4);
        let e_flags = 0x0600_0002u32 | ((sm_arch & 0xff) << 8);
        put(&mut image, 48, u64::from(e_flags), 4);
        put(&mut image, 52, 64, 2);
        put(&mut image, 58, 64, 2);

        let mut shdrs: Vec<(u32, u32, u64, usize, usize, u32, u32, u64, usize)> = vec![
            (0, 0, 0, 0, 0, 0, 0, 0, 0),
        ];
        let mut push_sec = |name: u32, kind: u32, flags: u64, link: u32, info: u32, align: u64, stride: usize, data: &[u8], nobits_size: usize| {
            let offset = if kind == SHT_NOBITS {
                image.len()
            } else {
                let off = image.len();
                image.extend_from_slice(data);
                off
            };
            let size = if kind == SHT_NOBITS { nobits_size } else { data.len() };
            shdrs.push((name, kind, flags, offset, size, link, info, align, stride));
        };
        push_sec(sh_shstrtab, SHT_STRTAB, 0, 0, 0, 1, 0, &shstrtab, 0);
        push_sec(sh_strtab, SHT_STRTAB, 0, 0, 0, 1, 0, &strtab, 0);
        push_sec(sh_symtab, SHT_SYMTAB, 0, 2, 1, 8, 24, &symtab, 0);
        for &(name_off, _, size) in &text_sections {
            push_sec(name_off, 1, SHF_ALLOC | 4, 0, 0, 16, 0, &vec![0x90u8; size], 0);
        }
        push_sec(sh_nvinfo, SHT_CUDA_INFO, 0, 3, 0, 4, 0, &nvinfo, 0);
        for (&(_, kind, flags, size, ref data), &name_off) in extra_sections.iter().zip(&extra_name_offs) {
            push_sec(name_off, kind, flags, 0, 0, 8, 0, data, size);
        }

        let shoff = image.len();
        for (name, kind, flags, offset, size, link, info, align, stride) in &shdrs {
            let mut sh = [0u8; 64];
            put(&mut sh, 0, u64::from(*name), 4);
            put(&mut sh, 4, u64::from(*kind), 4);
            put(&mut sh, 8, *flags, 8);
            put(&mut sh, 24, *offset as u64, 8);
            put(&mut sh, 32, *size as u64, 8);
            put(&mut sh, 40, u64::from(*link), 4);
            put(&mut sh, 44, u64::from(*info), 4);
            put(&mut sh, 48, *align, 8);
            put(&mut sh, 56, *stride as u64, 8);
            image.extend_from_slice(&sh);
        }
        put(&mut image, 40, shoff as u64, 8);
        put(&mut image, 60, shdrs.len() as u64, 2);
        put(&mut image, 62, 1, 2);
        image
    }

    fn prepare_for_link(image: &[u8]) -> ExportResult<Vec<u8>> {
        let info = inspect_for_consolidation(image)?;
        prepare_relocatable_cubin(image, &info).map(Cow::into_owned)
    }

    /// Assert that Helios core loading statically bounds every exported function in the module
    /// its `wire::Function` names.
    fn assert_helios_bounds_every_function(
        modules: &BTreeMap<String, Arc<[u8]>>,
        functions: &[wire::Function],
    ) {
        for function in functions {
            let image = modules.get(&function.module).unwrap();
            let needs = helios_core::runtime_core::cubin_kernel_stack_needs(image).unwrap();
            assert!(
                matches!(needs.get(&function.symbol), Some(Some(_))),
                "Helios must bound {} in {}",
                function.symbol,
                function.module
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn nvjitlink_candidates_name_existing_override_files_before_ambient_locations() {
        let root = tempfile::tempdir().unwrap();
        let touch = |relative: &str| {
            let path = root.path().join(relative);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(&path, b"").unwrap();
            path
        };
        let preloaded = touch("preload/libnvJitLink.so.13");
        touch("preload/libcudart.so.13");
        let wheel_lib = touch("wheel/lib/libnvJitLink.so.13");
        let unversioned = touch("search/libnvJitLink.so");
        let legacy = touch("search/libnvJitLink.so.12");
        let toolkit_lib64 = touch("toolkit/lib64/libnvJitLink.so.13");
        let toolkit_target = touch("toolkit/targets/x86_64-linux/lib/libnvJitLink.so");
        let path_lib = touch("path/libnvJitLink.so.13");
        let mapped = touch("mapped/libnvJitLink.so.13");

        let preload = format!(
            "{} {}:{}:{}",
            root.path().join("preload/libcudart.so.13").display(),
            root.path().join("missing/libnvJitLink.so.13").display(),
            preloaded.display(),
            wheel_lib.display(),
        );
        let search_path = std::env::join_paths([
            root.path().join("wheel/lib"),
            root.path().join("missing"),
            root.path().join("search"),
        ])
        .unwrap();
        // The preload entries are kept in order and a file reached again through the search
        // path is listed once; missing files and other libraries are skipped.
        assert_eq!(
            explicit_nvjitlink_candidates(Some(OsStr::new(&preload)), Some(&search_path)),
            vec![preloaded, wheel_lib, unversioned, legacy]
        );
        assert!(explicit_nvjitlink_candidates(None, None).is_empty());

        let maps = format!(
            "7f00-7f10 r-xp 00000000 00:1f 12 {}\n\
             7f10-7f20 r-xp 00000000 00:1f 13 {} (deleted)\n\
             7f20-7f30 r-xp 00000000 00:1f 14 {}\n\
             7f30-7f40 r--p 00000000 00:00 0 [heap]\n",
            mapped.display(),
            root.path().join("gone/libnvJitLink.so.13").display(),
            toolkit_lib64.display(),
        );
        // Ambient search-path directories (Windows `PATH`) follow the toolkit roots, so a
        // library they hold competes on version and wins ties only after the toolkit's.
        let ambient_path =
            std::env::join_paths([root.path().join("path"), root.path().join("toolkit/lib64")])
                .unwrap();
        let mut expected = vec![toolkit_lib64, toolkit_target, path_lib, mapped];
        expected.extend(
            ["/usr/local/cuda/lib64/libnvJitLink.so", "/opt/cuda/lib64/libnvJitLink.so"]
                .map(PathBuf::from)
                .into_iter()
                .filter(|path| path.is_file()),
        );
        expected.extend(NVJITLINK_FILE_NAMES.map(PathBuf::from));
        assert_eq!(
            ambient_nvjitlink_candidates(
                &[root.path().join("toolkit")],
                Some(&ambient_path),
                Some(&maps)
            ),
            expected
        );
    }

    #[test]
    fn nvjitlink_selection_prefers_the_highest_reported_version() {
        assert_eq!(highest_version_index(&[]), None);
        assert_eq!(highest_version_index(&[None, None]), Some(0));
        assert_eq!(
            highest_version_index(&[Some((13, 2)), None, Some((13, 5)), Some((12, 9))]),
            Some(2)
        );
        // Equal versions keep discovery order, and minor versions compare numerically.
        assert_eq!(
            highest_version_index(&[Some((13, 10)), Some((13, 5)), Some((13, 10))]),
            Some(0)
        );
        assert_eq!(highest_version_index(&[None, Some((12, 0))]), Some(1));
    }

    struct FixedLinker(Vec<u8>);

    impl CubinLinker for FixedLinker {
        fn label(&self) -> String {
            "fixed test linker".to_owned()
        }

        fn link_cubins(&self, _arch: &str, _inputs: &[(&str, &[u8])]) -> ExportResult<Vec<u8>> {
            Ok(self.0.clone())
        }
    }

    fn two_module_fixture(
        in_a: Vec<u8>,
        in_b: Vec<u8>,
    ) -> (Vec<String>, BTreeMap<String, Arc<[u8]>>, Vec<Kernel>, Vec<wire::Function>) {
        let discovered = vec!["m0".to_owned(), "m1".to_owned()];
        let modules: BTreeMap<String, Arc<[u8]>> = BTreeMap::from([
            ("m0".to_owned(), Arc::from(in_a)),
            ("m1".to_owned(), Arc::from(in_b)),
        ]);
        let kernels = vec![
            Kernel { function: 1, module: "m0".into(), arguments: vec![] },
            Kernel { function: 2, module: "m1".into(), arguments: vec![] },
        ];
        let functions = vec![
            wire::Function { module: "m0".into(), symbol: "ka".into(), parameter_sizes: vec![], attributes: vec![] },
            wire::Function { module: "m1".into(), symbol: "kb".into(), parameter_sizes: vec![], attributes: vec![] },
        ];
        (discovered, modules, kernels, functions)
    }

    struct MockMergeLinker {
        fail_on_symbol: Option<String>,
        drop_symbol: Option<String>,
    }

    impl CubinLinker for MockMergeLinker {
        fn label(&self) -> String {
            "merging test linker".to_owned()
        }

        fn link_cubins(&self, _arch: &str, inputs: &[(&str, &[u8])]) -> ExportResult<Vec<u8>> {
            let mut all_syms = Vec::new();
            let mut sm = 120u32;
            for &(_, data) in inputs {
                let info = inspect_for_consolidation(data)?;
                // Verify prepare_relocatable_cubin converted ET_EXEC -> ET_REL.
                assert_eq!(info.e_type, ET_REL);
                if let Some(s) = info.sm_arch {
                    sm = s;
                }
                for sym in info.defined_global_functions {
                    if self.fail_on_symbol.as_deref() == Some(sym.as_str()) {
                        return Err(invalid("simulated linker failure"));
                    }
                    if self.drop_symbol.as_deref() != Some(sym.as_str()) {
                        all_syms.push(sym);
                    }
                }
            }
            let refs: Vec<&str> = all_syms.iter().map(String::as_str).collect();
            Ok(consolidation_fixture_cubin(ET_EXEC, sm, &[], &refs))
        }
    }

    #[test]
    fn consolidate_stateless_modules_links_stateless_and_preserves_stateful_and_explicit() {
        let m0 = consolidation_fixture_cubin(ET_EXEC, 120, &[], &["kern_a"]);
        let m1 = consolidation_fixture_cubin(ET_EXEC, 120, &[], &["kern_b"]);
        // Colliding global symbol `kern_a` must split into a separate bucket instead of colliding.
        let m2_collide = consolidation_fixture_cubin(ET_EXEC, 120, &[], &["kern_a"]);
        let m3 = consolidation_fixture_cubin(ET_EXEC, 120, &[], &["kern_c"]);
        // Stateful module with .nv.global must remain standalone.
        let m_stateful = consolidation_fixture_cubin(
            ET_EXEC,
            120,
            &[(b".nv.global", SHT_NOBITS, SHF_ALLOC | SHF_WRITE, 16, vec![])],
            &["kern_stateful"],
        );
        // Explicit non-discovered module must remain standalone.
        let m_explicit = consolidation_fixture_cubin(ET_EXEC, 120, &[], &["kern_explicit"]);

        let discovered = vec![
            "mod-0".to_owned(),
            "mod-1".to_owned(),
            "mod-2".to_owned(),
            "mod-3".to_owned(),
            "mod-stateful".to_owned(),
        ];
        let mut modules: BTreeMap<String, Arc<[u8]>> = BTreeMap::from([
            ("mod-0".to_owned(), Arc::from(m0)),
            ("mod-1".to_owned(), Arc::from(m1)),
            ("mod-2".to_owned(), Arc::from(m2_collide)),
            ("mod-3".to_owned(), Arc::from(m3)),
            ("mod-stateful".to_owned(), Arc::from(m_stateful)),
            ("explicit-mod".to_owned(), Arc::from(m_explicit)),
        ]);
        let mut kernels = vec![
            Kernel { function: 1, module: "mod-0".into(), arguments: vec![] },
            Kernel { function: 2, module: "mod-1".into(), arguments: vec![] },
            Kernel { function: 3, module: "mod-2".into(), arguments: vec![] },
            Kernel { function: 4, module: "mod-3".into(), arguments: vec![] },
            Kernel { function: 5, module: "mod-stateful".into(), arguments: vec![] },
            Kernel { function: 6, module: "explicit-mod".into(), arguments: vec![] },
        ];
        let mut functions: Vec<wire::Function> = [
            ("mod-0", "kern_a"),
            ("mod-1", "kern_b"),
            ("mod-2", "kern_a"),
            ("mod-3", "kern_c"),
            ("mod-stateful", "kern_stateful"),
            ("explicit-mod", "kern_explicit"),
        ]
        .into_iter()
        .map(|(m, s)| wire::Function {
            module: m.into(),
            symbol: s.into(),
            parameter_sizes: vec![],
            attributes: vec![],
        })
        .collect();

        let linker = MockMergeLinker {
            fail_on_symbol: None,
            drop_symbol: None,
        };
        let stats = consolidate_stateless_modules(
            &discovered,
            &mut modules,
            &mut kernels,
            &mut functions,
            &linker,
        )
        .unwrap();

        // mod-0, mod-1, mod-3 pack into one fat cubin (kern_a, kern_b, kern_c);
        // mod-2 (colliding kern_a) stays standalone (bucket of 1 < min_modules_to_link=2);
        // mod-stateful and explicit-mod stay standalone.
        assert_eq!(
            stats,
            ConsolidationStats {
                eligible_modules: 4,
                consolidated_modules: 3,
                fat_cubins: 1,
                singleton_modules: 1,
                ..ConsolidationStats::default()
            }
        );
        assert!(modules.contains_key("fat-cubin-sm120-0"));
        assert!(modules.contains_key("mod-2"));
        assert!(modules.contains_key("mod-stateful"));
        assert!(modules.contains_key("explicit-mod"));
        assert!(!modules.contains_key("mod-0"));
        assert!(!modules.contains_key("mod-1"));
        assert!(!modules.contains_key("mod-3"));

        // kernels and functions must stay remapped identically.
        for (k, f) in kernels.iter().zip(&functions) {
            assert_eq!(k.module, f.module);
        }
        assert_eq!(functions[0].module, "fat-cubin-sm120-0");
        assert_eq!(functions[1].module, "fat-cubin-sm120-0");
        assert_eq!(functions[2].module, "mod-2");
        assert_eq!(functions[3].module, "fat-cubin-sm120-0");
        assert_eq!(functions[4].module, "mod-stateful");
        assert_eq!(functions[5].module, "explicit-mod");
    }

    #[test]
    fn consolidate_stateless_modules_falls_back_cleanly_on_linker_or_verification_failure() {
        for (linker, failure) in [
            (
                MockMergeLinker {
                    fail_on_symbol: Some("kern_b".into()),
                    drop_symbol: None,
                },
                "sm_120: simulated linker failure; sm_120a: simulated linker failure",
            ),
            (
                MockMergeLinker {
                    fail_on_symbol: None,
                    drop_symbol: Some("kern_b".into()),
                },
                "sm_120: kernel kern_b of m1 is not defined; \
                 sm_120a: kernel kern_b of m1 is not defined",
            ),
        ] {
            let discovered = vec!["m0".to_owned(), "m1".to_owned()];
            let mut modules: BTreeMap<String, Arc<[u8]>> = BTreeMap::from([
                ("m0".to_owned(), Arc::from(consolidation_fixture_cubin(ET_EXEC, 120, &[], &["kern_a"]))),
                ("m1".to_owned(), Arc::from(consolidation_fixture_cubin(ET_EXEC, 120, &[], &["kern_b"]))),
            ]);
            let mut kernels = vec![
                Kernel { function: 1, module: "m0".into(), arguments: vec![] },
                Kernel { function: 2, module: "m1".into(), arguments: vec![] },
            ];
            let mut functions = vec![
                wire::Function { module: "m0".into(), symbol: "kern_a".into(), parameter_sizes: vec![], attributes: vec![] },
                wire::Function { module: "m1".into(), symbol: "kern_b".into(), parameter_sizes: vec![], attributes: vec![] },
            ];
            let stats = consolidate_stateless_modules(
                &discovered,
                &mut modules,
                &mut kernels,
                &mut functions,
                &linker,
            )
            .unwrap();
            assert_eq!(
                stats,
                ConsolidationStats {
                    eligible_modules: 2,
                    fallback_modules: 2,
                    failed_buckets: 1,
                    first_failure: Some(failure.to_owned()),
                    ..ConsolidationStats::default()
                }
            );
            assert!(modules.contains_key("m0"));
            assert!(modules.contains_key("m1"));
            assert_eq!(functions[0].module, "m0");
            assert_eq!(functions[1].module, "m1");
        }
        let long = format!("first\n\n  second {}", "x".repeat(MAX_FAILURE_CHARS));
        let concise = concise_failure(&long);
        assert!(concise.starts_with("first second x"));
        assert_eq!(concise.chars().count(), MAX_FAILURE_CHARS + 1);
        assert!(concise.ends_with('…'));
    }

    #[allow(clippy::too_many_arguments)]
    fn rich_cubin_fixture(
        e_type: u16,
        e_flags: u32,
        funcs: &[(&str, Option<u64>, Option<(u32, u32, u32)>)],
        extra_secs: &[(&str, u32, u64, &[u8], u64)],
        extra_syms: &[(&str, u8, u16, u64, u64)],
    ) -> Vec<u8> {
        let mut shstrtab = vec![0u8];
        let mut strtab = vec![0u8];
        let add_str = |buf: &mut Vec<u8>, s: &str| -> u32 {
            let off = buf.len() as u32;
            buf.extend_from_slice(s.as_bytes());
            buf.push(0);
            off
        };

        struct SecSpec {
            name_off: u32,
            kind: u32,
            flags: u64,
            link: u32,
            info: u32,
            entsize: u64,
            size_override: Option<u64>,
            data: Vec<u8>,
        }
        let mut secs: Vec<SecSpec> = Vec::new();
        // 0: NULL
        secs.push(SecSpec {
            name_off: 0,
            kind: 0,
            flags: 0,
            link: 0,
            info: 0,
            entsize: 0,
            size_override: None,
            data: vec![],
        });
        // 1: .shstrtab (filled later)
        let shstr_name = add_str(&mut shstrtab, ".shstrtab");
        secs.push(SecSpec {
            name_off: shstr_name,
            kind: SHT_STRTAB,
            flags: 0,
            link: 0,
            info: 0,
            entsize: 0,
            size_override: None,
            data: vec![],
        });
        // 2: .strtab (filled later)
        let str_name = add_str(&mut shstrtab, ".strtab");
        secs.push(SecSpec {
            name_off: str_name,
            kind: SHT_STRTAB,
            flags: 0,
            link: 0,
            info: 0,
            entsize: 0,
            size_override: None,
            data: vec![],
        });
        // 3: .symtab (filled later)
        let sym_name = add_str(&mut shstrtab, ".symtab");
        secs.push(SecSpec {
            name_off: sym_name,
            kind: SHT_SYMTAB,
            flags: 0,
            link: 2,
            info: 1,
            entsize: 24,
            size_override: None,
            data: vec![],
        });

        let mut symtab = vec![0u8; 24]; // null symbol
        let mut nvinfo = Vec::<u8>::new();
        let push_sym = |symtab: &mut Vec<u8>,
                        strtab: &mut Vec<u8>,
                        name: &str,
                        info: u8,
                        shndx: u16,
                        val: u64,
                        size: u64|
         -> u32 {
            let sym_idx = (symtab.len() / 24) as u32;
            let noff = add_str(strtab, name);
            let mut entry = vec![0u8; 24];
            put(&mut entry, 0, u64::from(noff), 4);
            entry[4] = info;
            put(&mut entry, 6, u64::from(shndx), 2);
            put(&mut entry, 8, val, 8);
            put(&mut entry, 16, size, 8);
            symtab.extend_from_slice(&entry);
            sym_idx
        };

        for &(fn_name, shared_sz, info_tuple) in funcs {
            let text_idx = secs.len() as u16;
            let tname = add_str(&mut shstrtab, &format!(".text.{fn_name}"));
            secs.push(SecSpec {
                name_off: tname,
                kind: SHT_PROGBITS,
                flags: 0x6,
                link: 0,
                info: 0,
                entsize: 0,
                size_override: None,
                data: vec![0u8; 16],
            });
            let sym_idx = push_sym(
                &mut symtab,
                &mut strtab,
                fn_name,
                (STB_GLOBAL << 4) | STT_FUNC,
                text_idx,
                0,
                16,
            );
            if let Some(sh_sz) = shared_sz {
                let sname = add_str(&mut shstrtab, &format!(".nv.shared.{fn_name}"));
                secs.push(SecSpec {
                    name_off: sname,
                    kind: SHT_NOBITS,
                    flags: 0x43,
                    link: 0,
                    info: u32::from(text_idx),
                    entsize: 0,
                    size_override: Some(sh_sz),
                    data: vec![],
                });
            }
            if let Some((frame, min_s, regs)) = info_tuple {
                for (attr, val) in [
                    (EIATTR_FRAME_SIZE, frame),
                    (EIATTR_MIN_STACK_SIZE, min_s),
                    (EIATTR_REGCOUNT, regs),
                ] {
                    nvinfo.extend_from_slice(&[4, attr, 8, 0]);
                    nvinfo.extend_from_slice(&sym_idx.to_le_bytes());
                    nvinfo.extend_from_slice(&val.to_le_bytes());
                }
            }
        }

        if !nvinfo.is_empty() {
            let iname = add_str(&mut shstrtab, ".nv.info");
            secs.push(SecSpec {
                name_off: iname,
                kind: SHT_CUDA_INFO,
                flags: 0,
                link: 3,
                info: 0,
                entsize: 0,
                size_override: None,
                data: nvinfo,
            });
        }

        for &(sec_name, kind, flags, data, size_ov) in extra_secs {
            let n = add_str(&mut shstrtab, sec_name);
            secs.push(SecSpec {
                name_off: n,
                kind,
                flags,
                link: if kind == SHT_CUDA_MERC_SYMTAB { 2 } else { 0 },
                info: 0,
                entsize: if kind == SHT_CUDA_MERC_SYMTAB { 24 } else { 0 },
                size_override: (kind == SHT_NOBITS).then_some(size_ov),
                data: data.to_vec(),
            });
        }

        for &(sname, info, shndx, val, size) in extra_syms {
            push_sym(&mut symtab, &mut strtab, sname, info, shndx, val, size);
        }

        secs[1].data = shstrtab;
        secs[2].data = strtab;
        secs[3].data = symtab;

        let mut img = vec![0u8; 64];
        img[0..4].copy_from_slice(b"\x7fELF");
        img[4] = 2;
        img[5] = 1;
        img[6] = 1;
        img[8] = 8; // CUDA ABI v8 -> sm in (e_flags >> 8) & 0xff
        put(&mut img, 16, u64::from(e_type), 2);
        put(&mut img, 18, EM_CUDA, 2);
        put(&mut img, 20, 1, 4);
        put(&mut img, 48, u64::from(e_flags), 4);
        put(&mut img, 52, 64, 2);
        put(&mut img, 58, 64, 2);
        put(&mut img, 60, secs.len() as u64, 2);
        put(&mut img, 62, 1, 2);

        let mut shdrs = Vec::new();
        for s in &secs {
            let off = if s.kind == 0 || s.kind == SHT_NOBITS {
                0usize
            } else {
                while img.len() % 8 != 0 {
                    img.push(0);
                }
                let o = img.len();
                img.extend_from_slice(&s.data);
                o
            };
            let sz = s.size_override.unwrap_or(s.data.len() as u64);
            let mut sh = vec![0u8; 64];
            put(&mut sh, 0, u64::from(s.name_off), 4);
            put(&mut sh, 4, u64::from(s.kind), 4);
            put(&mut sh, 8, s.flags, 8);
            put(&mut sh, 24, off as u64, 8);
            put(&mut sh, 32, sz, 8);
            put(&mut sh, 40, u64::from(s.link), 4);
            put(&mut sh, 44, u64::from(s.info), 4);
            put(&mut sh, 48, 8, 8);
            put(&mut sh, 56, s.entsize, 8);
            shdrs.extend_from_slice(&sh);
        }
        while img.len() % 8 != 0 {
            img.push(0);
        }
        let shoff = img.len() as u64;
        img.extend_from_slice(&shdrs);
        put(&mut img, 40, shoff, 8);
        img
    }

    #[test]
    fn prepare_relocatable_subtracts_reserved_smem_cap_and_rejects_unsafe_layouts() {
        let e_flags = 0x0600_7802; // sm_120
        let img = rich_cubin_fixture(
            ET_EXEC,
            e_flags,
            &[("k_smem", Some(0x440), Some((0, 0, 12)))],
            &[],
            &[(".nv.reservedSmem.cap", (STB_WEAK << 4) | 1, 0, 0x400, 4)],
        );
        let rel = prepare_for_link(&img).unwrap();
        let rel_info = inspect_for_consolidation(&rel).unwrap();
        assert_eq!(rel_info.e_type, ET_REL);
        assert_eq!(rel_info.shared_section_sizes.get("k_smem"), Some(&0x40));

        // Underflow (.nv.shared < .nv.reservedSmem.cap) must fail closed.
        let underflow = rich_cubin_fixture(
            ET_EXEC,
            e_flags,
            &[("k_bad", Some(0x200), Some((0, 0, 12)))],
            &[],
            &[(".nv.reservedSmem.cap", (STB_WEAK << 4) | 1, 0, 0x400, 4)],
        );
        assert!(prepare_for_link(&underflow).is_err());

        // Non-zero stack frame on ET_EXEC must be rejected (ET_REL is allowed).
        let stack_exec = rich_cubin_fixture(
            ET_EXEC,
            e_flags,
            &[("k_frame", None, Some((0x100, 0x100, 24)))],
            &[],
            &[],
        );
        assert!(prepare_for_link(&stack_exec).is_err());
        let stack_rel = rich_cubin_fixture(
            ET_REL,
            e_flags,
            &[("k_frame", None, Some((0x100, 0x100, 24)))],
            &[],
            &[],
        );
        assert!(prepare_for_link(&stack_rel).is_ok());

        // Pure Mercury cubin (EF_CUDA_MERCURY or SHT_CUDA_MERC_SYMTAB) must be rejected.
        let merc_flag = rich_cubin_fixture(
            ET_EXEC,
            e_flags | EF_CUDA_MERCURY,
            &[("k_merc", None, Some((0, 0, 10)))],
            &[],
            &[],
        );
        assert!(prepare_for_link(&merc_flag).is_err());
        let merc_symtab = rich_cubin_fixture(
            ET_EXEC,
            e_flags,
            &[],
            &[(".nv.merc.symtab", SHT_CUDA_MERC_SYMTAB, SHF_CUDA_MERCURY, &[0u8; 24], 0)],
            &[],
        );
        assert!(prepare_for_link(&merc_symtab).is_err());

        // Legacy ABI (< 8) sm_89 cubin with virtual-arch bit 0x10000 in e_flags MUST NOT be
        // misclassified as pure Mercury.
        let mut legacy_sm89 = rich_cubin_fixture(
            ET_EXEC,
            0x0001_0059, // sm_89 with bit 16 set in legacy e_flags
            &[("k_sm89", None, Some((0, 0, 16)))],
            &[],
            &[],
        );
        legacy_sm89[8] = 7; // abi_version < 8
        let sm89_info = inspect_for_consolidation(&legacy_sm89).unwrap();
        assert_eq!(sm89_info.sm_arch, Some(89));
        assert!(!sm89_info.is_pure_mercury);
        assert!(prepare_for_link(&legacy_sm89).is_ok());

        // ET_REL parity MUST reject frame-only output (missing both min_stack_size and max_stack_size).
        let inp_rel = FunctionNvInfoAttrs {
            frame_size: Some(0x80),
            min_stack_size: None,
            max_stack_size: Some(0),
            regcount: Some(24),
            has_conflicting_duplicate: false,
        };
        let frame_only_out = FunctionNvInfoAttrs {
            frame_size: Some(0x80),
            min_stack_size: None,
            max_stack_size: None,
            regcount: Some(24),
            has_conflicting_duplicate: false,
        };
        assert!(!nv_info_parity_matches(ET_REL, Some(&inp_rel), Some(&frame_only_out)));

        // ET_REL link finalization may raise or first record the maximum call-tree stack size
        // and may omit a placeholder 0 maximum, but never lowers or drops a recorded one.
        let with_max = |max_stack_size| FunctionNvInfoAttrs {
            frame_size: Some(0x80),
            min_stack_size: Some(0x80),
            max_stack_size,
            regcount: Some(24),
            has_conflicting_duplicate: false,
        };
        for (before, after, accepted) in [
            (Some(0), Some(0x200), true),
            (None, Some(0x200), true),
            (Some(0x100), Some(0x200), true),
            (Some(0x100), Some(0x100), true),
            (Some(0), None, true),
            (Some(0x200), Some(0x100), false),
            (Some(0x100), None, false),
        ] {
            assert_eq!(
                nv_info_parity_matches(ET_REL, Some(&with_max(before)), Some(&with_max(after))),
                accepted,
                "max stack {before:?} -> {after:?}"
            );
        }
        // Finalized inputs keep every attribute exactly.
        assert!(!nv_info_parity_matches(
            ET_EXEC,
            Some(&with_max(Some(0))),
            Some(&with_max(Some(0x200)))
        ));
    }

    #[test]
    fn bucketing_isolates_reserved_smem_profiles_and_strict_weak_symbols_and_arch_targets() {
        assert_eq!(target_arch_candidates_for_sm(80), vec!["sm_80"]);
        assert_eq!(target_arch_candidates_for_sm(120), vec!["sm_120", "sm_120a"]);

        let e_flags = 0x0600_7802;
        // Non-reserved weak undefined symbol MUST set has_undef_global_symbols = true.
        let weak_undef = rich_cubin_fixture(
            ET_EXEC,
            e_flags,
            &[("k_wundef", None, None)],
            &[],
            &[("user_weak_helper", (STB_WEAK << 4) | STT_FUNC, 0, 0, 0)],
        );
        assert!(inspect_for_consolidation(&weak_undef).unwrap().has_undef_global_symbols);

        // Non-reserved weak defined object symbol MUST be tracked for bucket collision avoidance.
        let weak_def = rich_cubin_fixture(
            ET_EXEC,
            e_flags,
            &[("k_wdef", None, None)],
            &[],
            &[("user_weak_alias", (STB_WEAK << 4) | 1, 4, 0, 8)],
        );
        assert!(
            inspect_for_consolidation(&weak_def)
                .unwrap()
                .defined_global_symbols
                .contains("user_weak_alias")
        );

        // Different .nv.shared.reserved.* profiles must NOT share a bucket!
        struct CountingLinker(std::sync::atomic::AtomicUsize);
        impl CubinLinker for CountingLinker {
            fn label(&self) -> String {
                "counting test linker".to_owned()
            }

            fn link_cubins(&self, _arch: &str, _inputs: &[(&str, &[u8])]) -> ExportResult<Vec<u8>> {
                self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                Err(invalid("should not be called for singleton buckets"))
            }
        }
        let img0 = rich_cubin_fixture(
            ET_EXEC,
            e_flags,
            &[("ka", None, Some((0, 0, 10)))],
            &[(".nv.shared.reserved.0", SHT_NOBITS, 0x3, &[], 0x40)],
            &[],
        );
        let img1 = rich_cubin_fixture(
            ET_EXEC,
            e_flags,
            &[("kb", None, Some((0, 0, 10)))],
            &[(".nv.shared.reserved.0", SHT_NOBITS, 0x3, &[], 0x80)],
            &[],
        );
        let discovered = vec!["m0".to_owned(), "m1".to_owned()];
        let mut modules: BTreeMap<String, Arc<[u8]>> = BTreeMap::from([
            ("m0".to_owned(), Arc::from(img0)),
            ("m1".to_owned(), Arc::from(img1)),
        ]);
        let mut kernels = vec![
            Kernel { function: 1, module: "m0".into(), arguments: vec![] },
            Kernel { function: 2, module: "m1".into(), arguments: vec![] },
        ];
        let mut functions = vec![
            wire::Function { module: "m0".into(), symbol: "ka".into(), parameter_sizes: vec![], attributes: vec![] },
            wire::Function { module: "m1".into(), symbol: "kb".into(), parameter_sizes: vec![], attributes: vec![] },
        ];
        let linker = CountingLinker(std::sync::atomic::AtomicUsize::new(0));
        let stats = consolidate_stateless_modules(
            &discovered,
            &mut modules,
            &mut kernels,
            &mut functions,
            &linker,
        )
        .unwrap();
        assert_eq!(
            stats,
            ConsolidationStats {
                eligible_modules: 2,
                singleton_modules: 2,
                ..ConsolidationStats::default()
            }
        );
        assert_eq!(linker.0.load(std::sync::atomic::Ordering::SeqCst), 0);
    }

    #[test]
    fn post_link_verification_rejects_smem_drift_nvinfo_drift_and_strip_debug_failure() {
        let e_flags = 0x0600_7802;
        let in_a = rich_cubin_fixture(
            ET_EXEC,
            e_flags,
            &[("ka", Some(0x440), Some((0, 0, 12)))],
            &[],
            &[(".nv.reservedSmem.cap", (STB_WEAK << 4) | 1, 0, 0x400, 4)],
        );
        let in_b = rich_cubin_fixture(
            ET_EXEC,
            e_flags,
            &[("kb", Some(0x400), Some((0, 0, 14)))],
            &[],
            &[(".nv.reservedSmem.cap", (STB_WEAK << 4) | 1, 0, 0x400, 4)],
        );

        let bad_cases = [
            // 1. Doubled .nv.shared.ka (0x440 -> 0x840)
            rich_cubin_fixture(
                ET_EXEC,
                e_flags,
                &[
                    ("ka", Some(0x840), Some((0, 0, 12))),
                    ("kb", Some(0x400), Some((0, 0, 14))),
                ],
                &[],
                &[],
            ),
            // 2. Altered regcount in .nv.info (12 -> 16)
            rich_cubin_fixture(
                ET_EXEC,
                e_flags,
                &[
                    ("ka", Some(0x440), Some((0, 0, 16))),
                    ("kb", Some(0x400), Some((0, 0, 14))),
                ],
                &[],
                &[],
            ),
            // 3. Linked cubin left as ET_REL instead of ET_EXEC
            rich_cubin_fixture(
                ET_REL,
                e_flags,
                &[
                    ("ka", Some(0x440), Some((0, 0, 12))),
                    ("kb", Some(0x400), Some((0, 0, 14))),
                ],
                &[],
                &[],
            ),
            // 4. strip_debug fails due to SHF_ALLOC on .debug_info -> must fall back to standalone!
            rich_cubin_fixture(
                ET_EXEC,
                e_flags,
                &[
                    ("ka", Some(0x440), Some((0, 0, 12))),
                    ("kb", Some(0x400), Some((0, 0, 14))),
                ],
                &[(".debug_info", SHT_PROGBITS, SHF_ALLOC, &[1, 2, 3, 4], 0)],
                &[],
            ),
        ];

        for bad_out in bad_cases {
            let discovered = vec!["m0".to_owned(), "m1".to_owned()];
            let mut modules: BTreeMap<String, Arc<[u8]>> = BTreeMap::from([
                ("m0".to_owned(), Arc::from(in_a.clone())),
                ("m1".to_owned(), Arc::from(in_b.clone())),
            ]);
            let mut kernels = vec![
                Kernel { function: 1, module: "m0".into(), arguments: vec![] },
                Kernel { function: 2, module: "m1".into(), arguments: vec![] },
            ];
            let mut functions = vec![
                wire::Function { module: "m0".into(), symbol: "ka".into(), parameter_sizes: vec![], attributes: vec![] },
                wire::Function { module: "m1".into(), symbol: "kb".into(), parameter_sizes: vec![], attributes: vec![] },
            ];
            let linker = FixedLinker(bad_out);
            let stats = consolidate_stateless_modules(
                &discovered,
                &mut modules,
                &mut kernels,
                &mut functions,
                &linker,
            )
            .unwrap();
            assert_eq!(stats.fat_cubins, 0);
            assert_eq!((stats.fallback_modules, stats.failed_buckets), (2, 1));
            assert!(modules.contains_key("m0") && modules.contains_key("m1"));
        }
    }

    fn sval_records(records: &[(u8, &[u8])]) -> Vec<u8> {
        let mut out = Vec::new();
        for &(attr, payload) in records {
            out.extend_from_slice(&[4, attr, payload.len() as u8, 0]);
            out.extend_from_slice(payload);
        }
        out
    }

    fn symbol_value(symbol: u32, value: u32) -> Vec<u8> {
        [symbol.to_le_bytes(), value.to_le_bytes()].concat()
    }

    #[test]
    fn inspection_applies_helios_nv_info_rules_and_unbounded_sentinel() {
        let e_flags = 0x0600_7802;
        let with_extra = |section: &str, data: &[u8]| {
            rich_cubin_fixture(
                ET_REL,
                e_flags,
                &[("ka", None, Some((0, 0, 12)))],
                &[(section, SHT_CUDA_INFO, 0, data, 0)],
                &[],
            )
        };
        // `ka` is symbol 1 in every fixture; records from a second `.nv.info` section accumulate.
        let two_infos = with_extra(
            ".nv.info",
            &sval_records(&[(EIATTR_MAX_STACK_SIZE, &symbol_value(1, 0x20))]),
        );
        let info = inspect_for_consolidation(&two_infos).unwrap();
        assert!(!info.has_malformed_nv_info);
        let attrs = &info.nv_info_attrs["ka"];
        assert_eq!((attrs.min_stack_size, attrs.max_stack_size), (Some(0), Some(0x20)));

        // Stack records Helios rejects for their payload size, and a stack attribute in a
        // non-SVAL format, mark the image malformed.
        let crs_eight_bytes = with_extra(
            ".nv.info.ka",
            &sval_records(&[(EIATTR_CRS_STACK_SIZE, &symbol_value(0, 0))]),
        );
        let frame_twelve_bytes = with_extra(
            ".nv.info",
            &sval_records(&[(EIATTR_FRAME_SIZE, &[symbol_value(1, 0), vec![0; 4]].concat())]),
        );
        for image in [&crs_eight_bytes, &frame_twelve_bytes] {
            assert!(inspect_for_consolidation(image).unwrap().has_malformed_nv_info);
            assert!(helios_core::runtime_core::cubin_kernel_stack_needs(image).is_err());
        }
        // Helios skips a CRS record in a non-SVAL format, so such a record is malformed rather
        // than ignored.
        let frame_hval = with_extra(".nv.info", &[3, EIATTR_FRAME_SIZE, 0x10, 0]);
        let crs_hval = with_extra(".nv.info.ka", &[3, EIATTR_CRS_STACK_SIZE, 0, 0]);
        for image in [&frame_hval, &crs_hval] {
            assert!(inspect_for_consolidation(image).unwrap().has_malformed_nv_info);
        }

        // The unbounded sentinel in a CRS or call-tree stack record is detected, matching the
        // Helios classification of `ka` as unbounded.
        let crs_unbounded = with_extra(
            ".nv.info.ka",
            &sval_records(&[(EIATTR_CRS_STACK_SIZE, &UNBOUNDED_STACK_SENTINEL.to_le_bytes())]),
        );
        let max_unbounded = with_extra(
            ".nv.info",
            &sval_records(&[(EIATTR_MAX_STACK_SIZE, &symbol_value(1, UNBOUNDED_STACK_SENTINEL))]),
        );
        for image in [&crs_unbounded, &max_unbounded] {
            let info = inspect_for_consolidation(image).unwrap();
            assert!(info.has_unbounded_stack && !info.has_malformed_nv_info);
            let needs = helios_core::runtime_core::cubin_kernel_stack_needs(image).unwrap();
            assert_eq!(needs.get("ka"), Some(&None));
        }

        let bounded = FunctionNvInfoAttrs {
            frame_size: Some(0x100),
            min_stack_size: Some(0x100),
            max_stack_size: Some(0),
            regcount: Some(24),
            has_conflicting_duplicate: false,
        };
        let unbounded_min = FunctionNvInfoAttrs {
            min_stack_size: Some(UNBOUNDED_STACK_SENTINEL),
            ..bounded.clone()
        };
        assert!(nv_info_parity_matches(ET_REL, Some(&bounded), Some(&bounded)));
        assert!(!nv_info_parity_matches(ET_REL, Some(&bounded), Some(&unbounded_min)));
        assert!(!nv_info_parity_matches(ET_EXEC, Some(&unbounded_min), Some(&unbounded_min)));

        // Differing duplicate records keep the largest value, as Helios does, and mark the
        // symbol conflicting on either side of a link.
        let regcount_conflict = with_extra(
            ".nv.info",
            &sval_records(&[(EIATTR_REGCOUNT, &symbol_value(1, 64))]),
        );
        let info = inspect_for_consolidation(&regcount_conflict).unwrap();
        assert!(info.has_conflicting_nv_info() && !info.has_malformed_nv_info);
        assert_eq!(info.nv_info_attrs["ka"].regcount, Some(64));
        let conflicting = FunctionNvInfoAttrs {
            has_conflicting_duplicate: true,
            ..bounded.clone()
        };
        assert!(!nv_info_parity_matches(ET_REL, Some(&conflicting), Some(&bounded)));
        assert!(!nv_info_parity_matches(ET_REL, Some(&bounded), Some(&conflicting)));

        // A relocatable module with conflicting records stays standalone before linking, so
        // its sibling has no link partner and no link is attempted.
        let (discovered, mut modules, mut kernels, mut functions) = two_module_fixture(
            regcount_conflict,
            rich_cubin_fixture(ET_REL, e_flags, &[("kb", None, Some((0, 0, 14)))], &[], &[]),
        );
        let linker = FixedLinker(Vec::new());
        let stats = consolidate_stateless_modules(
            &discovered,
            &mut modules,
            &mut kernels,
            &mut functions,
            &linker,
        )
        .unwrap();
        assert_eq!(
            stats,
            ConsolidationStats {
                eligible_modules: 1,
                singleton_modules: 1,
                ..ConsolidationStats::default()
            }
        );
        assert_eq!((functions[0].module.as_str(), functions[1].module.as_str()), ("m0", "m1"));
    }

    #[test]
    fn bucketing_separates_elf_types_and_excludes_undersized_shared_sections() {
        struct CountingLinker(std::sync::atomic::AtomicUsize);
        impl CubinLinker for CountingLinker {
            fn label(&self) -> String {
                "counting test linker".to_owned()
            }

            fn link_cubins(&self, _arch: &str, _inputs: &[(&str, &[u8])]) -> ExportResult<Vec<u8>> {
                self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                Err(invalid("singleton buckets are never linked"))
            }
        }
        let e_flags = 0x0600_7802;
        let (discovered, mut modules, mut kernels, mut functions) = two_module_fixture(
            rich_cubin_fixture(ET_REL, e_flags, &[("ka", None, Some((0, 0, 12)))], &[], &[]),
            rich_cubin_fixture(ET_EXEC, e_flags, &[("kb", None, Some((0, 0, 14)))], &[], &[]),
        );
        let linker = CountingLinker(std::sync::atomic::AtomicUsize::new(0));
        let stats = consolidate_stateless_modules(
            &discovered,
            &mut modules,
            &mut kernels,
            &mut functions,
            &linker,
        )
        .unwrap();
        assert_eq!(
            stats,
            ConsolidationStats {
                eligible_modules: 2,
                singleton_modules: 2,
                ..ConsolidationStats::default()
            }
        );
        assert_eq!(linker.0.load(std::sync::atomic::Ordering::SeqCst), 0);

        // A `.nv.shared.kc` section smaller than `.nv.reservedSmem.cap` keeps only its own
        // module standalone; its siblings still link.
        let cap = [(".nv.reservedSmem.cap", (STB_WEAK << 4) | 1, 0, 0x400, 4)];
        let module = |name: &str, shared: u64, regs: u32| {
            rich_cubin_fixture(ET_EXEC, e_flags, &[(name, Some(shared), Some((0, 0, regs)))], &[], &cap)
        };
        let undersized = module("kc", 0x200, 16);
        assert!(prepare_for_link(&undersized).is_err());
        let discovered = vec!["m0".to_owned(), "m1".to_owned(), "m2".to_owned()];
        let mut modules: BTreeMap<String, Arc<[u8]>> = BTreeMap::from([
            ("m0".to_owned(), Arc::from(module("ka", 0x440, 12))),
            ("m1".to_owned(), Arc::from(module("kb", 0x400, 14))),
            ("m2".to_owned(), Arc::from(undersized)),
        ]);
        let mut kernels: Vec<Kernel> = ["m0", "m1", "m2"]
            .into_iter()
            .zip(1..)
            .map(|(module, function)| Kernel { function, module: module.into(), arguments: vec![] })
            .collect();
        let mut functions: Vec<wire::Function> = [("m0", "ka"), ("m1", "kb"), ("m2", "kc")]
            .into_iter()
            .map(|(module, symbol)| wire::Function {
                module: module.into(),
                symbol: symbol.into(),
                parameter_sizes: vec![],
                attributes: vec![],
            })
            .collect();
        let linked = rich_cubin_fixture(
            ET_EXEC,
            e_flags,
            &[
                ("ka", Some(0x440), Some((0, 0, 12))),
                ("kb", Some(0x400), Some((0, 0, 14))),
            ],
            &[],
            &[],
        );
        let stats = consolidate_stateless_modules(
            &discovered,
            &mut modules,
            &mut kernels,
            &mut functions,
            &FixedLinker(linked),
        )
        .unwrap();
        assert_eq!(
            stats,
            ConsolidationStats {
                eligible_modules: 2,
                consolidated_modules: 2,
                fat_cubins: 1,
                ..ConsolidationStats::default()
            }
        );
        assert_eq!(functions[0].module, "fat-cubin-sm120-0");
        assert_eq!(functions[1].module, "fat-cubin-sm120-0");
        assert_eq!(functions[2].module, "m2");
        assert_helios_bounds_every_function(&modules, &functions);
    }

    #[test]
    fn post_link_verification_checks_structure_and_helios_stack_bounds_for_et_rel_buckets() {
        let e_flags = 0x0600_7802;
        let crs_unbounded =
            sval_records(&[(EIATTR_CRS_STACK_SIZE, &UNBOUNDED_STACK_SENTINEL.to_le_bytes())]);
        let linked = |ka_min: u32,
                      extra_secs: &[(&str, u32, u64, &[u8], u64)],
                      extra_syms: &[(&str, u8, u16, u64, u64)]| {
            rich_cubin_fixture(
                ET_EXEC,
                e_flags,
                &[("ka", None, Some((0, ka_min, 12))), ("kb", None, Some((0, 0, 14)))],
                extra_secs,
                extra_syms,
            )
        };
        let run = |output: Vec<u8>| {
            let (discovered, mut modules, mut kernels, mut functions) = two_module_fixture(
                rich_cubin_fixture(ET_REL, e_flags, &[("ka", None, Some((0, 0, 12)))], &[], &[]),
                rich_cubin_fixture(ET_REL, e_flags, &[("kb", None, Some((0, 0, 14)))], &[], &[]),
            );
            let stats = consolidate_stateless_modules(
                &discovered,
                &mut modules,
                &mut kernels,
                &mut functions,
                &FixedLinker(output),
            )
            .unwrap();
            (stats, modules, functions)
        };

        // A linked call-tree bound may grow up to the 1 MiB Helios stack ceiling.
        let ceiling = helios_core::runtime_core::MAX_KERNEL_STACK_BYTES as u32;
        for ka_min in [0, ceiling] {
            let (stats, modules, functions) = run(linked(ka_min, &[], &[]));
            assert_eq!(stats.fat_cubins, 1);
            assert_eq!(functions[0].module, "fat-cubin-sm120-0");
            assert_helios_bounds_every_function(&modules, &functions);
        }

        // `.nv.prototype` without a `CG_ICALL` call-graph subsection: Helios rejects the module.
        let prototype = linked(0, &[(".nv.prototype", SHT_CUDA_PROTOTYPE, 0, &[0; 8], 0)], &[]);
        assert!(helios_core::runtime_core::cubin_kernel_stack_needs(&prototype).is_err());
        // `SHN_XINDEX` symbol index.
        let xindex = linked(0, &[], &[("ka_xindex", 0, SHN_XINDEX, 0, 0)]);
        assert!(inspect_for_consolidation(&strip_debug(&xindex).unwrap())
            .unwrap()
            .has_invalid_symbol_layout);
        // Unbounded minimum stack and CRS stack sentinels.
        let min_unbounded = linked(UNBOUNDED_STACK_SENTINEL, &[], &[]);
        let crs = linked(0, &[(".nv.info.ka", SHT_CUDA_INFO, 0, &crs_unbounded, 0)], &[]);
        // A linked bound above the Helios stack ceiling.
        let over_ceiling = linked(ceiling + 1, &[], &[]);
        // A linked kernel without a stack record.
        let kb_unrecorded = rich_cubin_fixture(
            ET_EXEC,
            e_flags,
            &[("ka", None, Some((0, 0, 12))), ("kb", None, None)],
            &[],
            &[],
        );
        for output in [prototype, xindex, min_unbounded, crs, over_ceiling, kb_unrecorded] {
            let (stats, modules, functions) = run(output);
            assert_eq!(stats.fat_cubins, 0);
            assert_eq!((stats.fallback_modules, stats.failed_buckets), (2, 1));
            assert!(modules.contains_key("m0") && modules.contains_key("m1"));
            assert_eq!(functions[0].module, "m0");
        }

        // A standalone kernel without a Helios stack bound fails verification, so its module
        // stays out of every bucket instead of failing the link of its siblings.
        assert!(!helios_stack_need_preserved(ET_REL, None, Some(&Some(0))));
        assert!(!helios_stack_need_preserved(ET_REL, Some(&None), Some(&Some(0))));
        let (discovered, mut modules, mut kernels, mut functions) = two_module_fixture(
            rich_cubin_fixture(ET_REL, e_flags, &[("ka", None, None)], &[], &[]),
            rich_cubin_fixture(ET_REL, e_flags, &[("kb", None, Some((0, 0, 14)))], &[], &[]),
        );
        let stats = consolidate_stateless_modules(
            &discovered,
            &mut modules,
            &mut kernels,
            &mut functions,
            &FixedLinker(linked(0, &[], &[])),
        )
        .unwrap();
        assert_eq!(
            stats,
            ConsolidationStats {
                eligible_modules: 1,
                singleton_modules: 1,
                ..ConsolidationStats::default()
            }
        );
        assert_eq!(functions[0].module, "m0");
    }

    #[test]
    fn et_rel_shared_memory_parity_accounts_for_the_reserved_cap_added_by_link_finalization() {
        let e_flags = 0x0600_7802;
        // Relocatable inputs reference `.nv.reservedSmem.cap` as an undefined weak symbol. `ka`
        // declares 0x40 bytes of static shared memory; `kb` declares none.
        let input_cap = [(".nv.reservedSmem.cap", (STB_WEAK << 4) | 1, 0, 0x400, 4)];
        let linked_cap = [(".nv.reservedSmem.cap", (STB_GLOBAL << 4) | 1, 0, 0x400, 4)];
        let fat_cubins = |ka_linked: Option<u64>, kb_linked: Option<u64>| {
            let (discovered, mut modules, mut kernels, mut functions) = two_module_fixture(
                rich_cubin_fixture(
                    ET_REL,
                    e_flags,
                    &[("ka", Some(0x40), Some((0, 0, 12)))],
                    &[],
                    &input_cap,
                ),
                rich_cubin_fixture(ET_REL, e_flags, &[("kb", None, Some((0, 0, 14)))], &[], &input_cap),
            );
            let linked = rich_cubin_fixture(
                ET_EXEC,
                e_flags,
                &[("ka", ka_linked, Some((0, 0, 12))), ("kb", kb_linked, Some((0, 0, 14)))],
                &[],
                &linked_cap,
            );
            consolidate_stateless_modules(
                &discovered,
                &mut modules,
                &mut kernels,
                &mut functions,
                &FixedLinker(linked),
            )
            .unwrap()
            .fat_cubins
        };
        // Finalization adds the cap once to `ka`'s static region; `kb` keeps no section.
        assert_eq!(fat_cubins(Some(0x440), None), 1);
        // A missing or doubled cap, a dropped section, or a section `kb` did not declare.
        for (ka, kb) in [
            (Some(0x40), None),
            (Some(0x840), None),
            (None, None),
            (Some(0x440), Some(0x400)),
            (Some(0x440), Some(0)),
        ] {
            assert_eq!(fat_cubins(ka, kb), 0, "ka {ka:?}, kb {kb:?}");
        }
        // Finalized inputs already include the cap and must keep their exact size.
        assert!(shared_size_preserved(ET_EXEC, 0x400, Some(&0x440), Some(&0x440)));
        assert!(!shared_size_preserved(ET_EXEC, 0x400, Some(&0x40), Some(&0x440)));
    }

    /// Driver entry points for loading and launching cubins in the real-linker test.
    struct TestDriver {
        _library: Library,
        load_data: unsafe extern "C" fn(*mut *mut c_void, *const c_void) -> c_int,
        unload: unsafe extern "C" fn(*mut c_void) -> c_int,
        get_function: unsafe extern "C" fn(*mut *mut c_void, *mut c_void, *const c_char) -> c_int,
        get_attribute: unsafe extern "C" fn(*mut c_int, c_int, *mut c_void) -> c_int,
        alloc: unsafe extern "C" fn(*mut u64, usize) -> c_int,
        free: unsafe extern "C" fn(u64) -> c_int,
        copy_to_host: unsafe extern "C" fn(*mut c_void, u64, usize) -> c_int,
        synchronize: unsafe extern "C" fn() -> c_int,
        #[allow(clippy::type_complexity)]
        launch: unsafe extern "C" fn(
            *mut c_void,
            c_uint,
            c_uint,
            c_uint,
            c_uint,
            c_uint,
            c_uint,
            c_uint,
            *mut c_void,
            *mut *mut c_void,
            *mut *mut c_void,
        ) -> c_int,
    }

    impl TestDriver {
        /// Load the driver and make device 0's primary context current on this thread.
        fn current_device_zero() -> Self {
            unsafe {
                let library = Library::new("libcuda.so.1").expect("CUDA driver library");
                let init = *library
                    .get::<unsafe extern "C" fn(c_uint) -> c_int>(b"cuInit\0")
                    .unwrap();
                let device_get = *library
                    .get::<unsafe extern "C" fn(*mut c_int, c_int) -> c_int>(b"cuDeviceGet\0")
                    .unwrap();
                let retain = *library
                    .get::<unsafe extern "C" fn(*mut *mut c_void, c_int) -> c_int>(
                        b"cuDevicePrimaryCtxRetain\0",
                    )
                    .unwrap();
                let set_current = *library
                    .get::<unsafe extern "C" fn(*mut c_void) -> c_int>(b"cuCtxSetCurrent\0")
                    .unwrap();
                assert_eq!(init(0), 0);
                let mut device = 0;
                assert_eq!(device_get(&mut device, 0), 0);
                let mut context = std::ptr::null_mut();
                assert_eq!(retain(&mut context, device), 0);
                assert_eq!(set_current(context), 0);
                Self {
                    load_data: *library.get(b"cuModuleLoadData\0").unwrap(),
                    unload: *library.get(b"cuModuleUnload\0").unwrap(),
                    get_function: *library.get(b"cuModuleGetFunction\0").unwrap(),
                    get_attribute: *library.get(b"cuFuncGetAttribute\0").unwrap(),
                    alloc: *library.get(b"cuMemAlloc_v2\0").unwrap(),
                    free: *library.get(b"cuMemFree_v2\0").unwrap(),
                    copy_to_host: *library.get(b"cuMemcpyDtoH_v2\0").unwrap(),
                    synchronize: *library.get(b"cuCtxSynchronize\0").unwrap(),
                    launch: *library.get(b"cuLaunchKernel\0").unwrap(),
                    _library: library,
                }
            }
        }

        /// Load `image`, then return `(shared bytes, local bytes, registers)` of `symbol` and its
        /// `int` output after one launch with `threads` threads, `dynamic_shared` bytes of
        /// dynamic shared memory, and an optional trailing `int` argument.
        fn run(
            &self,
            image: &[u8],
            symbol: &str,
            threads: u32,
            dynamic_shared: u32,
            scalar: Option<i32>,
        ) -> ((c_int, c_int, c_int), Vec<i32>) {
            unsafe {
                let mut module = std::ptr::null_mut();
                assert_eq!((self.load_data)(&mut module, image.as_ptr().cast()), 0);
                let mut function = std::ptr::null_mut();
                let name = CString::new(symbol).unwrap();
                assert_eq!((self.get_function)(&mut function, module, name.as_ptr()), 0);
                let attribute = |id| {
                    let mut value = 0;
                    assert_eq!((self.get_attribute)(&mut value, id, function), 0);
                    value
                };
                // CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, LOCAL_SIZE_BYTES, NUM_REGS.
                let attributes = (attribute(1), attribute(3), attribute(4));
                let bytes = threads as usize * 4;
                let mut output = 0u64;
                assert_eq!((self.alloc)(&mut output, bytes), 0);
                let mut scalar_value = scalar.unwrap_or(0);
                let mut params: Vec<*mut c_void> = vec![(&raw mut output).cast()];
                if scalar.is_some() {
                    params.push((&raw mut scalar_value).cast());
                }
                assert_eq!(
                    (self.launch)(
                        function,
                        1,
                        1,
                        1,
                        threads,
                        1,
                        1,
                        dynamic_shared,
                        std::ptr::null_mut(),
                        params.as_mut_ptr(),
                        std::ptr::null_mut(),
                    ),
                    0
                );
                assert_eq!((self.synchronize)(), 0);
                let mut host = vec![0i32; threads as usize];
                assert_eq!((self.copy_to_host)(host.as_mut_ptr().cast(), output, bytes), 0);
                assert_eq!((self.free)(output), 0);
                assert_eq!((self.unload)(module), 0);
                (attributes, host)
            }
        }
    }

    /// Requires `FLARE_RUN_CUDA_TESTS=1`, a loadable `libnvJitLink` and `libnvrtc`, and an SM120
    /// device 0. Each fat cubin must pass Helios stack analysis, load through the CUDA driver with
    /// the shared-memory, local-memory, and register attributes of the standalone module (only
    /// shared memory for kernels linked from relocatable objects, whose register allocation the
    /// link redoes), and compute the standalone kernel's output.
    #[test]
    fn real_nvjitlink_consolidates_sm120_cubins_offline_with_smem_and_stack_parity() {
        if std::env::var_os("FLARE_RUN_CUDA_TESTS").as_deref() != Some(std::ffi::OsStr::new("1")) {
            return;
        }
        let nvjitlink =
            NvJitLinkBackend::load().expect("FLARE_RUN_CUDA_TESTS=1 requires a loadable libnvJitLink");
        let version = nvjitlink
            .version()
            .expect("libnvJitLink must report its version through nvJitLinkVersion");
        let linker: &dyn CubinLinker = &nvjitlink;
        let driver = TestDriver::current_device_zero();
        type NvrtcCreateFn = unsafe extern "C" fn(
            *mut *mut c_void,
            *const c_char,
            *const c_char,
            c_int,
            *const *const c_char,
            *const *const c_char,
        ) -> c_int;
        type NvrtcCompileFn =
            unsafe extern "C" fn(*mut c_void, c_int, *const *const c_char) -> c_int;
        type NvrtcGetSizeFn = unsafe extern "C" fn(*mut c_void, *mut usize) -> c_int;
        type NvrtcGetBufFn = unsafe extern "C" fn(*mut c_void, *mut c_char) -> c_int;
        type NvrtcDestroyFn = unsafe extern "C" fn(*mut *mut c_void) -> c_int;

        let nvrtc = ["libnvrtc.so.13", "libnvrtc.so.12", "libnvrtc.so"]
            .into_iter()
            .find_map(|name| unsafe { Library::new(name).ok() })
            .expect("FLARE_RUN_CUDA_TESTS=1 requires a loadable libnvrtc");
        let threads = |count: i32, f: fn(i32) -> i32| (0..count).map(f).collect::<Vec<i32>>();
        let assert_driver_parity = |standalone: &[u8],
                                    fat: &[u8],
                                    symbol: &str,
                                    block: u32,
                                    dynamic_shared: u32,
                                    expected: &[i32]| {
            let (attributes, output) = driver.run(standalone, symbol, block, dynamic_shared, None);
            let (fat_attributes, fat_output) = driver.run(fat, symbol, block, dynamic_shared, None);
            assert_eq!(fat_attributes, attributes, "{symbol} driver attributes");
            assert_eq!(output, expected, "{symbol} standalone output");
            assert_eq!(fat_output, expected, "{symbol} fat cubin output");
        };
        let compile_cubin = |src: &str, arch: &str, reloc: bool| -> Vec<u8> {
            let create = *unsafe { nvrtc.get::<NvrtcCreateFn>(b"nvrtcCreateProgram\0").unwrap() };
            let compile = *unsafe { nvrtc.get::<NvrtcCompileFn>(b"nvrtcCompileProgram\0").unwrap() };
            let get_sz = *unsafe { nvrtc.get::<NvrtcGetSizeFn>(b"nvrtcGetCUBINSize\0").unwrap() };
            let get_buf = *unsafe { nvrtc.get::<NvrtcGetBufFn>(b"nvrtcGetCUBIN\0").unwrap() };
            let destroy = *unsafe { nvrtc.get::<NvrtcDestroyFn>(b"nvrtcDestroyProgram\0").unwrap() };
            let csrc = CString::new(src).unwrap();
            let cname = CString::new("k.cu").unwrap();
            let mut prog = std::ptr::null_mut();
            assert_eq!(
                unsafe {
                    create(
                        &mut prog,
                        csrc.as_ptr(),
                        cname.as_ptr(),
                        0,
                        std::ptr::null(),
                        std::ptr::null(),
                    )
                },
                0
            );
            let mut opts_owned = vec![CString::new(format!("--gpu-architecture={arch}")).unwrap()];
            if reloc {
                opts_owned.push(CString::new("--relocatable-device-code=true").unwrap());
            }
            let opts: Vec<*const c_char> = opts_owned.iter().map(|s| s.as_ptr()).collect();
            assert_eq!(unsafe { compile(prog, opts.len() as c_int, opts.as_ptr()) }, 0);
            let mut sz = 0usize;
            assert_eq!(unsafe { get_sz(prog, &mut sz) }, 0);
            let mut buf = vec![0u8; sz];
            assert_eq!(unsafe { get_buf(prog, buf.as_mut_ptr().cast()) }, 0);
            unsafe { destroy(&mut prog) };
            buf
        };

        let dyn99_src = r#"extern "C" __global__ void fat_dyn99(int *x) {
            extern __shared__ char dyn[];
            dyn[threadIdx.x] = (char)threadIdx.x;
            __syncthreads();
            x[threadIdx.x] = (int)dyn[threadIdx.x];
        }"#;
        let stat64_src = r#"extern "C" __global__ void fat_stat64(int *x) {
            __shared__ int smem[16];
            smem[threadIdx.x & 15] = threadIdx.x;
            __syncthreads();
            x[threadIdx.x] = smem[threadIdx.x & 15];
        }"#;
        let frame_src = r#"__noinline__ __device__ int stack_helper(int v) {
            volatile int buf[64];
            for (int i = 0; i < 64; ++i) buf[i] = v + i;
            return buf[v & 63];
        }
        extern "C" __global__ void fat_frame(int *x, int n) {
            x[threadIdx.x] = stack_helper(n + threadIdx.x);
        }"#;

        let plain_a_src = r#"extern "C" __global__ void fat_plain_a(int *x) { x[threadIdx.x] = threadIdx.x + 1; }"#;
        let plain_b_src = r#"extern "C" __global__ void fat_plain_b(int *x) { x[threadIdx.x] = threadIdx.x + 2; }"#;
        let img_pa = strip_debug(&compile_cubin(plain_a_src, "sm_120a", false)).unwrap();
        let img_pb = strip_debug(&compile_cubin(plain_b_src, "sm_120a", false)).unwrap();
        let img_frame = strip_debug(&compile_cubin(frame_src, "sm_120a", false)).unwrap();
        let in_frame_info = inspect_for_consolidation(&img_frame).unwrap();
        assert!(in_frame_info.has_nonzero_stack_or_calls);

        // 1. Stateless zero-stack ET_EXEC kernels consolidate while ET_EXEC stack-frame stays standalone.
        let disc_plain = vec!["m_pa".to_owned(), "m_pb".to_owned(), "m_frame".to_owned()];
        let mut mods_plain: BTreeMap<String, Arc<[u8]>> = BTreeMap::from([
            ("m_pa".to_owned(), Arc::from(img_pa)),
            ("m_pb".to_owned(), Arc::from(img_pb)),
            ("m_frame".to_owned(), Arc::from(img_frame)),
        ]);
        let mut kerns_plain = vec![
            Kernel { function: 1, module: "m_pa".into(), arguments: vec![] },
            Kernel { function: 2, module: "m_pb".into(), arguments: vec![] },
            Kernel { function: 3, module: "m_frame".into(), arguments: vec![] },
        ];
        let mut funcs_plain = vec![
            wire::Function { module: "m_pa".into(), symbol: "fat_plain_a".into(), parameter_sizes: vec![8], attributes: vec![] },
            wire::Function { module: "m_pb".into(), symbol: "fat_plain_b".into(), parameter_sizes: vec![8], attributes: vec![] },
            wire::Function { module: "m_frame".into(), symbol: "fat_frame".into(), parameter_sizes: vec![8, 4], attributes: vec![] },
        ];
        let standalone_plain = mods_plain.clone();
        let stats_plain = consolidate_stateless_modules(
            &disc_plain,
            &mut mods_plain,
            &mut kerns_plain,
            &mut funcs_plain,
            linker,
        )
        .unwrap();
        assert_eq!(
            (stats_plain.consolidated_modules, stats_plain.fat_cubins),
            (2, 1),
            "{} {stats_plain:?}",
            linker.label()
        );
        assert_helios_bounds_every_function(&mods_plain, &funcs_plain);
        let fat_plain_image = &mods_plain["fat-cubin-sm120-0"];
        assert_driver_parity(
            &standalone_plain["m_pa"],
            fat_plain_image,
            "fat_plain_a",
            32,
            0,
            &threads(32, |t| t + 1),
        );
        assert_driver_parity(
            &standalone_plain["m_pb"],
            fat_plain_image,
            "fat_plain_b",
            32,
            0,
            &threads(32, |t| t + 2),
        );
        assert!(mods_plain.contains_key("m_frame"), "ET_EXEC stack-frame cubin must remain standalone");
        assert_eq!(funcs_plain[2].module, "m_frame");
        let fat_plain = mods_plain.get("fat-cubin-sm120-0").unwrap();
        let fat_plain_info = inspect_for_consolidation(fat_plain).unwrap();
        assert_eq!(fat_plain_info.e_type, ET_EXEC);
        assert!(!fat_plain_info.is_stateful);
        assert!(!fat_plain_info.has_undef_global_symbols);
        assert!(fat_plain_info.finalized_text_functions.contains("fat_plain_a"));
        assert!(fat_plain_info.finalized_text_functions.contains("fat_plain_b"));

        // 2. Dynamic-SMEM (0x400 reserved) + 64 B static-SMEM (0x440) ET_EXEC kernels consolidate
        //    with exact 0x400 / 0x440 .nv.shared parity (never doubled to 0x800 / 0x840) on
        //    linker version 13.5 or later. Earlier libnvJitLink versions drop .nv.shared sections
        //    when re-linking converted ET_EXEC inputs, so the bucket must stay standalone.
        let img_dyn = strip_debug(&compile_cubin(dyn99_src, "sm_120a", false)).unwrap();
        let img_stat = strip_debug(&compile_cubin(stat64_src, "sm_120a", false)).unwrap();
        let in_dyn_info = inspect_for_consolidation(&img_dyn).unwrap();
        let in_stat_info = inspect_for_consolidation(&img_stat).unwrap();
        assert_eq!(in_dyn_info.shared_section_sizes.get("fat_dyn99"), Some(&0x400));
        assert_eq!(in_stat_info.shared_section_sizes.get("fat_stat64"), Some(&0x440));
        let discovered = vec!["m_dyn".to_owned(), "m_stat".to_owned()];
        let mut modules: BTreeMap<String, Arc<[u8]>> = BTreeMap::from([
            ("m_dyn".to_owned(), Arc::from(img_dyn)),
            ("m_stat".to_owned(), Arc::from(img_stat)),
        ]);
        let standalone_smem = modules.clone();
        let mut kernels = vec![
            Kernel { function: 1, module: "m_dyn".into(), arguments: vec![] },
            Kernel { function: 2, module: "m_stat".into(), arguments: vec![] },
        ];
        let mut functions = vec![
            wire::Function { module: "m_dyn".into(), symbol: "fat_dyn99".into(), parameter_sizes: vec![8], attributes: vec![] },
            wire::Function { module: "m_stat".into(), symbol: "fat_stat64".into(), parameter_sizes: vec![8], attributes: vec![] },
        ];
        let stats = consolidate_stateless_modules(
            &discovered,
            &mut modules,
            &mut kernels,
            &mut functions,
            linker,
        )
        .unwrap();
        assert_eq!(
            stats.fat_cubins == 1,
            version >= (13, 5),
            "{} at version {}.{} must consolidate reserved-SMEM cubins exactly from 13.5: {stats:?}",
            linker.label(),
            version.0,
            version.1
        );
        if stats.fat_cubins == 1 {
            assert_eq!(stats.consolidated_modules, 2);
            assert_helios_bounds_every_function(&modules, &functions);
            let fat = modules.get("fat-cubin-sm120-0").unwrap();
            assert_driver_parity(
                &standalone_smem["m_dyn"],
                fat,
                "fat_dyn99",
                32,
                32,
                &threads(32, |t| t),
            );
            assert_driver_parity(
                &standalone_smem["m_stat"],
                fat,
                "fat_stat64",
                16,
                0,
                &threads(16, |t| t),
            );
            let fat_info = inspect_for_consolidation(fat).unwrap();
            assert_eq!(fat_info.e_type, ET_EXEC);
            assert!(!fat_info.is_stateful);
            assert!(!fat_info.has_undef_global_symbols);
            assert_eq!(fat_info.shared_section_sizes.get("fat_dyn99"), Some(&0x400));
            assert_eq!(fat_info.shared_section_sizes.get("fat_stat64"), Some(&0x440));
            assert_eq!(
                fat_info.nv_info_attrs.get("fat_dyn99").and_then(|a| a.regcount),
                in_dyn_info.nv_info_attrs.get("fat_dyn99").and_then(|a| a.regcount)
            );
            assert_eq!(
                fat_info.nv_info_attrs.get("fat_stat64").and_then(|a| a.regcount),
                in_stat_info.nv_info_attrs.get("fat_stat64").and_then(|a| a.regcount)
            );
        } else {
            assert_eq!(stats.consolidated_modules, 0);
            assert_eq!(stats.fallback_modules, 2);
            assert!(modules.contains_key("m_dyn") && modules.contains_key("m_stat"));
        }

        // Genuine ET_REL stack-frame cubin consolidates cleanly with matching reserved-SMEM
        // profile and preserves exact frame/stack parity (unlike ET_EXEC re-linking)!
        let plain_src = r#"extern "C" __global__ void fat_plain(int *x) { x[threadIdx.x] = threadIdx.x; }"#;
        let rel_plain = compile_cubin(plain_src, "sm_120a", true);
        let rel_frame = compile_cubin(frame_src, "sm_120a", true);
        let in_rel_frame_info = inspect_for_consolidation(&rel_frame).unwrap();
        let disc_rel = vec!["r_plain".to_owned(), "r_frame".to_owned()];
        let mut mods_rel: BTreeMap<String, Arc<[u8]>> = BTreeMap::from([
            ("r_plain".to_owned(), Arc::from(rel_plain)),
            ("r_frame".to_owned(), Arc::from(rel_frame)),
        ]);
        let mut kerns_rel = vec![
            Kernel { function: 1, module: "r_plain".into(), arguments: vec![] },
            Kernel { function: 2, module: "r_frame".into(), arguments: vec![] },
        ];
        let mut funcs_rel = vec![
            wire::Function { module: "r_plain".into(), symbol: "fat_plain".into(), parameter_sizes: vec![8], attributes: vec![] },
            wire::Function { module: "r_frame".into(), symbol: "fat_frame".into(), parameter_sizes: vec![8, 4], attributes: vec![] },
        ];
        let stats_rel = consolidate_stateless_modules(
            &disc_rel,
            &mut mods_rel,
            &mut kerns_rel,
            &mut funcs_rel,
            linker,
        )
        .unwrap();
        assert_eq!(
            (stats_rel.consolidated_modules, stats_rel.fat_cubins),
            (2, 1),
            "{} {stats_rel:?}",
            linker.label()
        );
        assert_helios_bounds_every_function(&mods_rel, &funcs_rel);
        let fat_rel = mods_rel.get("fat-cubin-sm120-0").unwrap();
        // Relocatable inputs cannot load standalone, so outputs are checked against the kernel
        // definitions: `fat_frame(x, n)` stores `2 * (n + t)` for thread `t` because
        // `stack_helper(v)` returns `v + (v & 63)` and `v < 64`.
        let (_, plain_output) = driver.run(fat_rel, "fat_plain", 32, 0, None);
        assert_eq!(plain_output, threads(32, |t| t));
        let ((_, frame_local_bytes, _), frame_output) =
            driver.run(fat_rel, "fat_frame", 32, 0, Some(5));
        assert_eq!(frame_output, threads(32, |t| 2 * (5 + t)));
        assert!(frame_local_bytes >= 0x100);
        let fat_rel_info = inspect_for_consolidation(fat_rel).unwrap();
        let fat_frame_attrs = fat_rel_info.nv_info_attrs.get("fat_frame").unwrap();
        let in_frame_attrs = in_rel_frame_info.nv_info_attrs.get("fat_frame").unwrap();
        assert_eq!(fat_frame_attrs.frame_size, in_frame_attrs.frame_size);
        assert!(fat_frame_attrs.min_stack_size.is_some_and(|v| v >= 0x100));
        assert!(
            fat_frame_attrs.regcount.unwrap() >= in_frame_attrs.regcount.unwrap()
        );
        assert!(fat_rel_info.finalized_text_functions.contains("fat_plain"));
        assert!(fat_rel_info.finalized_text_functions.contains("fat_frame"));

        // Relocatable static shared-memory kernels consolidate on every tested linker version:
        // link finalization adds `.nv.reservedSmem.cap` once to the 64 B and 128 B static
        // regions, so both keep the static shared size of their whole-program standalone
        // builds. A relocatable `extern __shared__` array is an undefined global symbol until
        // the link resolves it, so the dynamic shared-memory kernel stays standalone.
        let stat128_src = r#"extern "C" __global__ void fat_stat128(int *x) {
            __shared__ int smem[32];
            smem[threadIdx.x & 31] = 2 * threadIdx.x;
            __syncthreads();
            x[threadIdx.x] = smem[threadIdx.x & 31];
        }"#;
        let img_stat128 = strip_debug(&compile_cubin(stat128_src, "sm_120a", false)).unwrap();
        let rel_dyn = compile_cubin(dyn99_src, "sm_120a", true);
        let rel_stat = compile_cubin(stat64_src, "sm_120a", true);
        let rel_stat128 = compile_cubin(stat128_src, "sm_120a", true);
        let in_rel_dyn_info = inspect_for_consolidation(&rel_dyn).unwrap();
        assert_eq!(in_rel_dyn_info.e_type, ET_REL);
        assert!(in_rel_dyn_info.has_undef_global_symbols);
        assert_eq!(
            inspect_for_consolidation(&rel_stat).unwrap().shared_section_sizes.get("fat_stat64"),
            Some(&0x40)
        );
        assert_eq!(
            inspect_for_consolidation(&rel_stat128)
                .unwrap()
                .shared_section_sizes
                .get("fat_stat128"),
            Some(&0x80)
        );
        let disc_rel_smem = vec!["r_dyn".to_owned(), "r_stat".to_owned(), "r_stat128".to_owned()];
        let mut mods_rel_smem: BTreeMap<String, Arc<[u8]>> = BTreeMap::from([
            ("r_dyn".to_owned(), Arc::from(rel_dyn)),
            ("r_stat".to_owned(), Arc::from(rel_stat)),
            ("r_stat128".to_owned(), Arc::from(rel_stat128)),
        ]);
        let mut kerns_rel_smem = vec![
            Kernel { function: 1, module: "r_dyn".into(), arguments: vec![] },
            Kernel { function: 2, module: "r_stat".into(), arguments: vec![] },
            Kernel { function: 3, module: "r_stat128".into(), arguments: vec![] },
        ];
        let mut funcs_rel_smem = vec![
            wire::Function { module: "r_dyn".into(), symbol: "fat_dyn99".into(), parameter_sizes: vec![8], attributes: vec![] },
            wire::Function { module: "r_stat".into(), symbol: "fat_stat64".into(), parameter_sizes: vec![8], attributes: vec![] },
            wire::Function { module: "r_stat128".into(), symbol: "fat_stat128".into(), parameter_sizes: vec![8], attributes: vec![] },
        ];
        let stats_rel_smem = consolidate_stateless_modules(
            &disc_rel_smem,
            &mut mods_rel_smem,
            &mut kerns_rel_smem,
            &mut funcs_rel_smem,
            linker,
        )
        .unwrap();
        assert_eq!(
            (stats_rel_smem.eligible_modules, stats_rel_smem.consolidated_modules),
            (2, 2),
            "{stats_rel_smem:?}"
        );
        assert_eq!(stats_rel_smem.fat_cubins, 1);
        assert_eq!(funcs_rel_smem[0].module, "r_dyn");
        assert_helios_bounds_every_function(&mods_rel_smem, &funcs_rel_smem);
        let fat_rel_smem = &mods_rel_smem["fat-cubin-sm120-0"];
        let fat_rel_smem_info = inspect_for_consolidation(fat_rel_smem).unwrap();
        assert_eq!(fat_rel_smem_info.shared_section_sizes.get("fat_stat64"), Some(&0x440));
        assert_eq!(fat_rel_smem_info.shared_section_sizes.get("fat_stat128"), Some(&0x480));
        let whole_program_stat64: &[u8] = &standalone_smem["m_stat"];
        for (symbol, block, standalone, expected) in [
            ("fat_stat64", 16, whole_program_stat64, threads(16, |t| t)),
            ("fat_stat128", 32, img_stat128.as_slice(), threads(32, |t| 2 * t)),
        ] {
            let ((standalone_shared, _, _), standalone_output) =
                driver.run(standalone, symbol, block, 0, None);
            let ((fat_shared, _, _), output) = driver.run(fat_rel_smem, symbol, block, 0, None);
            assert_eq!(fat_shared, standalone_shared, "{symbol} static shared bytes");
            assert_eq!(standalone_output, expected, "{symbol} standalone output");
            assert_eq!(output, expected, "{symbol} fat cubin output");
        }
    }
}
