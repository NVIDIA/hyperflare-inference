/*
 * SPDX-License-Identifier: Apache-2.0
 */

//! Physical layout of v4 records. The packet payload is opaque to Selene.

use super::{
    record::RankSizes,
    wire::packed_unit::{Kind, Representation},
    wire::{CodecCaps, PackedOffer, PackedUnit, RankPlanes},
};
use crate::{Result, geometry::invalid};
use prost::Message;

/// Header version byte for v4 packed records (raw records use `record::VERSION = 3`).
pub const REVISION: u32 = 4;
pub const MAX_DIRECTORY: usize = 2 * 1024 * 1024;
pub const MAX_UNITS: usize = 16384;
pub const MAX_RANKS: usize = 64;

/// Whether a record tail with `pages`, optional `row`, and `ranks` fits within `MAX_UNITS`.
pub(crate) fn fits_units(pages: usize, row: bool, ranks: usize) -> bool {
    pages
        .saturating_add(usize::from(row))
        .saturating_mul(ranks)
        <= MAX_UNITS
}

pub fn raw_reader() -> CodecCaps {
    CodecCaps {
        envelope_revision: REVISION,
        receive_profiles: Vec::new(),
    }
}

pub fn canonical_caps(caps: Option<&CodecCaps>) -> Result<Option<CodecCaps>> {
    let Some(caps) = caps else { return Ok(None) };
    if caps.receive_profiles.len() > 64 || caps.receive_profiles.iter().any(|p| p.len() != 32) {
        return Err(invalid("invalid codec profile set"));
    }
    let mut profiles = caps.receive_profiles.clone();
    profiles.sort_unstable();
    profiles.dedup();
    Ok(Some(CodecCaps {
        envelope_revision: caps.envelope_revision,
        receive_profiles: profiles,
    }))
}

pub fn permits<'a>(
    caps: Option<&CodecCaps>,
    profiles: impl IntoIterator<Item = &'a Vec<u8>>,
) -> bool {
    caps.is_some_and(|c| {
        c.envelope_revision == REVISION
            && !c.receive_profiles.is_empty()
            && profiles.into_iter().all(|p| c.receive_profiles.contains(p))
    })
}

pub fn permits_offer(caps: Option<&CodecCaps>, offer: &PackedOffer) -> bool {
    permits(caps, offer.units.iter().filter(|u| u.representation != Representation::Literal as i32).map(|u| &u.profile))
}

pub fn permits_holding(caps: Option<&CodecCaps>, packed: bool, profiles: &[Vec<u8>]) -> bool {
    (!packed && profiles.is_empty()) || permits(caps, profiles)
}

pub fn crc32(bytes: &[u8]) -> u32 {
    crc32fast::hash(bytes)
}

pub fn crc32_chunks(chunks: &[&[u8]]) -> u32 {
    let mut hash = crc32fast::Hasher::new();
    for chunk in chunks {
        hash.update(chunk);
    }
    hash.finalize()
}

/// Directory on disk, protected as one length-delimited blob.
#[derive(Clone, PartialEq, Message)]
pub(crate) struct Directory {
    #[prost(message, repeated, tag = "1")]
    pub ranks: Vec<RankPlanes>,
    #[prost(message, optional, tag = "2")]
    pub offer: Option<PackedOffer>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Layout {
    pub(crate) offer: PackedOffer,
    // Offset of each unit, and one end sentinel. Relative to the payload.
    offsets: Vec<u64>,
    // Index of the first unit of each page, then the first row unit.
    pages: Vec<usize>,
}

impl Eq for Layout {}

impl std::hash::Hash for Layout {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        // Exhaustive destructures keep Hash aligned with PartialEq whenever
        // fields are added to Layout, PackedOffer, or PackedUnit.
        let Self {
            offer: PackedOffer { first_page, units },
            offsets,
            pages,
        } = self;
        first_page.hash(state);
        units.len().hash(state);
        for PackedUnit {
            kind,
            logical_index,
            stored_rank,
            representation,
            profile,
            original_length,
            stored_length,
            replicas,
            stored_crc,
            original_crc,
            raw_xxh3,
        } in units
        {
            kind.hash(state);
            logical_index.hash(state);
            stored_rank.hash(state);
            representation.hash(state);
            profile.hash(state);
            original_length.hash(state);
            stored_length.hash(state);
            replicas.hash(state);
            stored_crc.hash(state);
            original_crc.hash(state);
            raw_xxh3.hash(state);
        }
        offsets.hash(state);
        pages.hash(state);
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Span {
    pub first: u32,
    pub pages: u32,
    pub row: bool,
    pub offset: u64,
    pub length: u64,
}

impl Layout {
    /// Windows contain whole pages. The row is one independent grant, even above the target size.
    pub fn windows(&self, skip: u32, row: bool, max: u64) -> Vec<Span> {
        let mut windows = Vec::new();
        let mut i = skip as usize;
        while i < self.page_count() {
            let mut end = i + 1;
            let offset = self.page_offset(i);
            while end < self.page_count()
                && end - i < 64
                && self.page_offset(end + 1) - offset <= max
            {
                end += 1
            }
            windows.push(Span {
                first: i as u32,
                pages: (end - i) as u32,
                row: false,
                offset,
                length: self.page_offset(end) - offset,
            });
            i = end;
        }
        if row && self.row_bytes() != 0 {
            windows.push(Span {
                first: self.page_count() as u32,
                pages: 0,
                row: true,
                offset: self.page_offset(self.page_count()),
                length: self.row_bytes(),
            });
        }
        windows
    }

    pub fn new(offer: PackedOffer, ranks: &[RankSizes], first: u64, tail: u32) -> Result<Self> {
        if ranks.is_empty()
            || ranks.len() > MAX_RANKS
            || offer.first_page != first
            || offer.units.is_empty()
            || offer.units.len() > MAX_UNITS
            || tail as usize > offer.units.len()
            || offer.encoded_len() > MAX_DIRECTORY
        {
            return Err(invalid(
                "packed directory exceeds bounds or has the wrong first page",
            ));
        }
        // Geometry from disk is untrusted. Check the padding before using the raw size accessors.
        use crate::geometry::padded_bytes;
        for rank in ranks {
            if rank.planes.is_empty()
                || rank.planes.contains(&0)
                || rank.row_bytes == 0
                || padded_bytes(rank.row_bytes).is_none()
                || rank
                    .planes
                    .iter()
                    .try_fold(0u64, |n, &p| n.checked_add(padded_bytes(p)?))
                    .is_none()
            {
                return Err(invalid("packed geometry exceeds address space"));
            }
        }
        let end = first
            .checked_add(tail.into())
            .ok_or_else(|| invalid("packed page overflow"))?;
        let mut offsets = vec![0u64];
        let mut pages = Vec::new();
        let mut i = 0;
        for (kind, index) in (first..end).map(|p| (Kind::Page, p)).chain(std::iter::once((Kind::Row, 0))) {
            pages.push(i);
            if kind == Kind::Row && i == offer.units.len() {
                break;
            }
            let mut seen = 0u64;
            let mut previous = None;
            while let Some(unit) = offer
                .units
                .get(i)
                .filter(|u| u.kind == kind as i32 && u.logical_index == index)
            {
                if previous.is_some_and(|p| p >= unit.stored_rank)
                    || unit.stored_length == 0
                    || unit.stored_length > unit.original_length
                    || unit.replicas.len() >= ranks.len()
                {
                    return Err(invalid("invalid packed unit order or size"));
                }
                previous = Some(unit.stored_rank);
                match Representation::try_from(unit.representation) {
                    Ok(Representation::Literal) if unit.profile.is_empty()
                        && unit.original_length == unit.stored_length
                        && unit.stored_crc == 0
                        && unit.original_crc == 0 => {}
                    Ok(Representation::Packet) if unit.profile.len() == 32 && unit.raw_xxh3 == 0 => {}
                    _ => return Err(invalid("unknown unit representation or checksum domain")),
                }
                let mut last = None;
                for rank in std::iter::once(&unit.stored_rank)
                    .chain(&unit.replicas)
                    .copied()
                {
                    let geometry = ranks
                        .get(rank as usize)
                        .ok_or_else(|| invalid("packed unit rank"))?;
                    let length = if kind == Kind::Page {
                        geometry.page_record_bytes()
                    } else {
                        geometry.row_record_bytes()
                    };
                    if last.is_some_and(|r| r >= rank)
                        || seen & (1u64 << rank) != 0
                        || length != unit.original_length
                    {
                        return Err(invalid("packed unit geometry or replica"));
                    }
                    last = Some(rank);
                    seen |= 1u64 << rank;
                }
                let next = offsets
                    .last()
                    .unwrap()
                    .checked_add(unit.stored_length)
                    .ok_or_else(|| invalid("packed length overflow"))?;
                offsets.push(next);
                i += 1;
            }
            if seen.count_ones() as usize != ranks.len() {
                return Err(invalid("incomplete packed rank coverage"));
            }
        }
        if i != offer.units.len() {
            return Err(invalid("unexpected trailing packed units"));
        }
        Ok(Self {
            offer,
            offsets,
            pages,
        })
    }

    pub fn offer(&self) -> &PackedOffer {
        &self.offer
    }
    pub fn physical_bytes(&self) -> u64 {
        *self.offsets.last().unwrap()
    }
    pub fn page_offset(&self, local: usize) -> u64 {
        self.offsets[self.pages[local]]
    }
    pub fn page_count(&self) -> usize {
        self.pages.len() - 1
    }
    pub fn row_bytes(&self) -> u64 {
        self.physical_bytes() - self.page_offset(self.page_count())
    }
    pub fn units(&self, first: usize, pages: usize, row: bool) -> Option<&[PackedUnit]> {
        let tail = self.page_count();
        let first = if pages == 0 && row { tail } else { first };
        let end = first.checked_add(pages)?;
        if end > tail || (row && end != tail) {
            return None;
        }
        let stop = if row {
            self.offer.units.len()
        } else {
            self.pages[end]
        };
        self.offer.units.get(self.pages[first]..stop)
    }
    pub fn required_profiles(&self, row: bool) -> Vec<Vec<u8>> {
        let mut profiles: Vec<_> = self
            .units(0, self.page_count(), row)
            .unwrap()
            .iter()
            .filter(|u| u.representation == Representation::Packet as i32)
            .map(|u| u.profile.clone())
            .collect();
        profiles.sort_unstable();
        profiles.dedup();
        profiles
    }
}

/// Authenticate the presented grant against the pinned selection before consuming it.
#[cfg(any(test, feature = "test-support"))]
pub fn verify_window(
    expected: &[PackedUnit],
    manifest: &super::wire::PackedWindow,
    bytes: &[u8],
) -> Result<()> {
    if expected != manifest.units {
        return Err(invalid("packed window differs from the pinned selection"));
    }
    verify_units(expected, bytes)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Checksum {
    Stored,
    Original,
}

impl std::fmt::Display for Checksum {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Stored => "stored codec checksum mismatch",
            Self::Original => "original codec checksum mismatch",
        })
    }
}

impl std::error::Error for Checksum {}

// Check before handing the bytes to a decoder, including on shared-memory reads.
pub fn verify_units(units: &[PackedUnit], bytes: &[u8]) -> Result<()> {
    let mut rest = bytes;
    for unit in units {
        let n = usize::try_from(unit.stored_length).map_err(|_| invalid("packed unit length"))?;
        let (data, tail) = rest
            .split_at_checked(n)
            .ok_or_else(|| invalid("short packed window"))?;
        let valid = match Representation::try_from(unit.representation) {
            Ok(Representation::Literal) => super::record::checksum(data) == unit.raw_xxh3,
            Ok(Representation::Packet) => crc32(data) == unit.stored_crc,
            _ => false,
        };
        if !valid {
            return Err(crate::Error::carrying(Checksum::Stored));
        }
        rest = tail;
    }
    if !rest.is_empty() {
        return Err(invalid("extra packed window bytes"));
    }
    Ok(())
}

/// Select the rank's units while retaining their offsets in the shared extent.
pub fn leg_units(
    window: &super::wire::PackedWindow,
    rank: Option<u32>,
) -> impl Iterator<Item = (u64, &PackedUnit)> {
    window
        .units
        .iter()
        .scan(0u64, |offset, u| {
            let at = *offset;
            *offset = at.checked_add(u.stored_length)?;
            Some((at, u))
        })
        .filter(move |(_, u)| rank.is_none_or(|r| r == u.stored_rank || u.replicas.contains(&r)))
}

/// Select the units owned by `rank` for outbound writes while retaining their offsets in the
/// shared window. Unlike [`leg_units`], replicas are excluded so every byte range in a shared
/// window has a single writer.
pub fn write_units(
    window: &super::wire::PackedWindow,
    rank: Option<u32>,
) -> impl Iterator<Item = (u64, &PackedUnit)> {
    window
        .units
        .iter()
        .scan(0u64, |offset, u| {
            let at = *offset;
            *offset = at.checked_add(u.stored_length)?;
            Some((at, u))
        })
        .filter(move |(_, u)| rank.is_none_or(|r| r == u.stored_rank))
}

/// Checked total byte length written by outbound `rank` (`stored_rank == r`, or all units when
/// `rank` is `None`). Fails if cumulative window offsets or the rank total overflow `u64`.
pub fn write_bytes(window: &super::wire::PackedWindow, rank: Option<u32>) -> Result<u64> {
    let mut total = 0u64;
    let mut owned = 0u64;
    for u in &window.units {
        total = total
            .checked_add(u.stored_length)
            .ok_or_else(|| invalid("packed window byte length overflow"))?;
        if rank.is_none_or(|r| r == u.stored_rank) {
            owned = owned
                .checked_add(u.stored_length)
                .ok_or_else(|| invalid("packed rank byte length overflow"))?;
        }
    }
    Ok(owned)
}

/// Scatter `rank`'s contiguous outbound packed bytes into their exact disjoint offsets inside
/// a shared window described by `units`.
///
/// # Safety
/// - `dst` must point to a writable allocation of at least `window_len` bytes across all unit
///   ranges where `unit.stored_rank == rank`.
/// - No other thread or process may concurrently read or write the byte ranges of units where
///   `unit.stored_rank == rank` for the duration of this call.
/// - The destination byte ranges owned by `rank` must not overlap the live `src` slice.
pub unsafe fn scatter_packed_disjoint(
    rank: u32,
    units: &[PackedUnit],
    dst: *mut u8,
    window_len: usize,
    src: &[u8],
) -> Result<()> {
    let mut total = 0usize;
    let mut owned = 0usize;
    for unit in units {
        let len = usize::try_from(unit.stored_length)
            .map_err(|_| invalid("packed unit length overflows usize"))?;
        total = total
            .checked_add(len)
            .ok_or_else(|| invalid("packed window length overflow"))?;
        if unit.stored_rank == rank {
            owned = owned
                .checked_add(len)
                .ok_or_else(|| invalid("rank packed length overflow"))?;
        }
    }
    if total != window_len {
        return Err(invalid("packed window length disagrees with its units"));
    }
    if owned != src.len() {
        return Err(invalid("rank packed payload length disagrees with its units"));
    }
    if owned == 0 {
        return Ok(());
    }
    if dst.is_null() {
        return Err(invalid("null packed window destination"));
    }
    let mut dst_cursor = 0usize;
    let mut src_cursor = 0usize;
    for unit in units {
        let len = unit.stored_length as usize;
        if unit.stored_rank == rank && len > 0 {
            // SAFETY: caller guarantees `dst..dst + window_len` is writable and `rank`'s unit
            // spans are disjoint from every other rank's spans; lengths were validated above.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    src.as_ptr().add(src_cursor),
                    dst.add(dst_cursor),
                    len,
                );
            }
            src_cursor += len;
        }
        dst_cursor += len;
    }
    Ok(())
}

/// Merge per-rank single-rank packed offers (`0..world`, each locally stored with
/// `stored_rank == 0`) into one canonical world-wide [`PackedOffer`] ordered by
/// `(Page, logical_index, stored_rank)` followed by optional `(Row, 0, stored_rank)`.
pub fn merge_rank_offers(offers: &[&PackedOffer], include_row: bool) -> Result<PackedOffer> {
    if offers.is_empty() {
        return Err(invalid("cannot merge empty packed offers"));
    }
    if offers.len() > MAX_RANKS {
        return Err(invalid("too many packed ranks"));
    }
    let world = u32::try_from(offers.len()).map_err(|_| invalid("too many packed ranks"))?;
    let first_page = offers[0].first_page;
    let mut per_rank_pages: Vec<Vec<&PackedUnit>> = Vec::with_capacity(offers.len());
    let mut per_rank_rows: Vec<Option<&PackedUnit>> = Vec::with_capacity(offers.len());
    let mut expected_pages: Option<usize> = None;

    for offer in offers {
        if offer.first_page != first_page {
            return Err(invalid("rank packed offers disagree on first_page"));
        }
        let mut pages = Vec::new();
        let mut row = None;
        for unit in &offer.units {
            if unit.stored_rank != 0 || !unit.replicas.is_empty() {
                return Err(invalid("single-rank packed offer must own rank 0 only"));
            }
            match Kind::try_from(unit.kind) {
                Ok(Kind::Page) => {
                    if row.is_some() {
                        return Err(invalid("page unit after row in rank packed offer"));
                    }
                    let expected_index = first_page
                        .checked_add(pages.len() as u64)
                        .ok_or_else(|| invalid("packed page index overflow"))?;
                    if unit.logical_index != expected_index {
                        return Err(invalid("out-of-order page in rank packed offer"));
                    }
                    pages.push(unit);
                }
                Ok(Kind::Row) => {
                    if unit.logical_index != 0 || row.is_some() {
                        return Err(invalid("invalid row unit in rank packed offer"));
                    }
                    row = Some(unit);
                }
                Err(_) => return Err(invalid("unknown packed unit kind")),
            }
        }
        match expected_pages {
            None => expected_pages = Some(pages.len()),
            Some(n) if n != pages.len() => {
                return Err(invalid("rank packed offers disagree on page count"));
            }
            Some(_) => {}
        }
        if include_row && row.is_none() {
            return Err(invalid("rank packed offer is missing its row unit"));
        }
        per_rank_pages.push(pages);
        per_rank_rows.push(row);
    }

    let page_count = expected_pages.unwrap_or(0);
    if !fits_units(page_count, include_row, offers.len()) {
        return Err(invalid("merged packed offer exceeds MAX_UNITS"));
    }
    let mut units = Vec::with_capacity(
        (page_count + usize::from(include_row)) * offers.len(),
    );
    for page in 0..page_count {
        for rank in 0..world {
            let mut u = per_rank_pages[rank as usize][page].clone();
            u.stored_rank = rank;
            u.replicas.clear();
            units.push(u);
        }
    }
    if include_row {
        for rank in 0..world {
            let mut u = per_rank_rows[rank as usize]
                .expect("validated above")
                .clone();
            u.stored_rank = rank;
            u.replicas.clear();
            units.push(u);
        }
    }
    Ok(PackedOffer { first_page, units })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::wire::PackedWindow;

    fn unit(rank: u32, data: &[u8], replicas: Vec<u32>) -> PackedUnit {
        PackedUnit {
            stored_rank: rank,
            replicas,
            representation: 1,
            profile: vec![4; 32],
            original_length: 4096,
            stored_length: data.len() as u64,
            stored_crc: crc32(data),
            original_crc: 7,
            ..Default::default()
        }
    }

    #[test]
    fn replica_legs_read_the_owner_bytes() {
        let a = unit(0, b"aaa", vec![2]);
        let b = unit(1, b"bb", vec![]);
        let window = PackedWindow { units: vec![a, b] };
        let ranks = vec![
            RankSizes {
                planes: vec![4096],
                row_bytes: 1
            };
            3
        ];
        let offer = PackedOffer {
            first_page: 0,
            units: window.units.clone(),
        };
        Layout::new(offer, &ranks, 0, 1).unwrap();
        for (rank, expected) in [
            (None, vec![(0, 3), (3, 2)]),
            (Some(1), vec![(3, 2)]),
            (Some(2), vec![(0, 3)]),
            (Some(0), vec![(0, 3)]),
        ] {
            let spans: Vec<_> = leg_units(&window, rank)
                .map(|(at, u)| (at, u.stored_length))
                .collect();
            assert_eq!(spans, expected);
        }
    }

    #[test]
    fn merge_rank_offers_interleaves_ranks_and_scatters_disjointly() {
        let p0_r0 = b"r0p0";
        let p1_r0 = b"r0-page1";
        let row_r0 = b"r0row";
        let p0_r1 = b"r1-page00";
        let p1_r1 = b"r1p1";
        let row_r1 = b"r1-row!!";

        let make_unit = |kind: Kind, logical_index: u64, data: &[u8]| PackedUnit {
            kind: kind as i32,
            logical_index,
            stored_rank: 0,
            replicas: vec![],
            representation: 1,
            profile: vec![4; 32],
            original_length: 4096,
            stored_length: data.len() as u64,
            stored_crc: crc32(data),
            original_crc: 7,
            ..Default::default()
        };
        let offer0 = PackedOffer {
            first_page: 3,
            units: vec![
                make_unit(Kind::Page, 3, p0_r0),
                make_unit(Kind::Page, 4, p1_r0),
                make_unit(Kind::Row, 0, row_r0),
            ],
        };
        let offer1 = PackedOffer {
            first_page: 3,
            units: vec![
                make_unit(Kind::Page, 3, p0_r1),
                make_unit(Kind::Page, 4, p1_r1),
                make_unit(Kind::Row, 0, row_r1),
            ],
        };

        let merged = merge_rank_offers(&[&offer0, &offer1], true).unwrap();
        let ranks = vec![
            RankSizes {
                planes: vec![4096],
                row_bytes: 4096,
            };
            2
        ];
        let layout = Layout::new(merged.clone(), &ranks, 3, 2).unwrap();
        let window_len = layout.physical_bytes() as usize;
        let mut window = vec![0u8; window_len];

        let mut r0_bytes = Vec::new();
        r0_bytes.extend_from_slice(p0_r0);
        r0_bytes.extend_from_slice(p1_r0);
        r0_bytes.extend_from_slice(row_r0);
        let mut r1_bytes = Vec::new();
        r1_bytes.extend_from_slice(p0_r1);
        r1_bytes.extend_from_slice(p1_r1);
        r1_bytes.extend_from_slice(row_r1);

        // SAFETY: window is uniquely owned here and ranks 0 and 1 cover disjoint ranges.
        unsafe {
            scatter_packed_disjoint(0, &merged.units, window.as_mut_ptr(), window_len, &r0_bytes)
                .unwrap();
            scatter_packed_disjoint(1, &merged.units, window.as_mut_ptr(), window_len, &r1_bytes)
                .unwrap();
        }
        verify_units(&merged.units, &window).unwrap();

        let no_row = merge_rank_offers(&[&offer0, &offer1], false).unwrap();
        let layout_no_row = Layout::new(no_row, &ranks, 3, 2).unwrap();
        assert_eq!(layout_no_row.row_bytes(), 0);

        let mut mismatch = offer1.clone();
        mismatch.first_page = 4;
        assert!(merge_rank_offers(&[&offer0, &mismatch], true).is_err());
    }

    #[test]
    fn packed_receive_checks_selection_length_and_stored_crc() {
        let expected = vec![unit(0, b"abc", vec![])];
        let window = PackedWindow {
            units: expected.clone(),
        };
        let mut mutated = window.clone();
        mutated.units[0].original_crc ^= 1;
        assert!(verify_window(&expected, &mutated, b"abc").is_err());
        assert!(verify_window(&expected, &window, b"abd").is_err());
        assert!(verify_window(&expected, &window, b"ab").is_err());
        assert!(verify_window(&expected, &window, b"abcd").is_err());
        verify_window(&expected, &window, b"abc").unwrap();
    }

    #[test]
    fn a_raw_only_receiver_or_missing_ack_cannot_receive_a_packet() {
        let literal = PackedOffer {
            units: vec![PackedUnit::default()],
            ..Default::default()
        };
        assert!(!permits_offer(Some(&raw_reader()), &literal));
        let need = vec![vec![9; 32]];
        assert!(!permits(None, &need));
        assert!(!permits(Some(&raw_reader()), &need));
        let mut caps = CodecCaps {
            envelope_revision: 4,
            receive_profiles: vec![vec![9; 32], vec![5; 32], vec![9; 32]],
        };
        let negotiated_caps = canonical_caps(Some(&caps)).unwrap().unwrap();
        assert_eq!(
            negotiated_caps.receive_profiles,
            vec![vec![5; 32], vec![9; 32]]
        );
        assert!(permits(Some(&negotiated_caps), &need));
        assert!(permits_offer(Some(&negotiated_caps), &literal));
        caps.receive_profiles[1].pop();
        assert!(canonical_caps(Some(&caps)).is_err());
    }

    #[test]
    fn fits_units_enforces_max_units_boundary() {
        // TP4: 4,095 pages + 1 row = 4,096 * 4 = 16,384 (fits); 4,096 pages + 1 row = 16,388 (exceeds).
        assert!(fits_units(4095, true, 4));
        assert!(!fits_units(4096, true, 4));
        assert!(fits_units(4096, false, 4));
        assert!(!fits_units(4097, false, 4));
        assert!(!fits_units(usize::MAX, true, 4));
    }
}
