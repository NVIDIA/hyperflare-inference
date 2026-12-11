/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use super::*;
use crate::{pool::RankRecords, record::HEADER_BYTES, testing::geometry};
use std::{path::Path, time::SystemTime};

fn key(tokens: u64) -> PrefixKey {
    PrefixKey {
        consumed_tokens: tokens,
        digest: [tokens as u8; 16],
    }
}

fn write(
    directory: &Path,
    geometry: &[CacheGeometry],
    tokens: u64,
    parent: Option<PrefixKey>,
    values: &[u8],
) -> Header {
    let mut header = Header::new(
        geometry,
        [1; 32],
        [2; 16],
        key(tokens),
        parent,
        [0; 16],
        values.len() as u32,
        SystemTime::now(),
    )
    .unwrap();
    header.row_checksum = record::checksum(&vec![tokens as u8; 4096]);
    let mut bytes = vec![0; header.length_with_row() as usize];
    bytes[..HEADER_BYTES].copy_from_slice(&header.encode().unwrap());
    for (page, &value) in values.iter().enumerate() {
        let at = header.page_segment as usize + page * 4096;
        bytes[at..at + 4096].fill(value);
        let sum = record::checksum(&bytes[at..at + 4096]);
        let at = header.checksum_segment() as usize + page * 8;
        bytes[at..at + 8].copy_from_slice(&sum.to_le_bytes());
    }
    bytes[header.row_segment as usize..].fill(tokens as u8);
    std::fs::write(directory.join(record::file_name(&header.key)), bytes).unwrap();
    header
}

#[test]
fn rank_records_read_slices_rows_and_chain_spills_with_persisted_sums() {
    let directory =
        std::env::temp_dir().join(format!("selene-pool-records-{}", std::process::id()));
    std::fs::create_dir_all(&directory).unwrap();
    let geometry = vec![geometry(64, &[("kv", 4096)], 4096)];
    let root = write(&directory, &geometry, 128, None, &[11, 22]);
    let tail = write(&directory, &geometry, 256, Some(root.key), &[33, 44]);
    let lock = crate::testing::directory_lock(&directory).unwrap();
    let mut records = DeferredRecords(Arc::new(Mutex::new(Some(Records {
        directory: directory.clone(),
        identity: [1; 32],
        fingerprint: [2; 16],
        layout: Layout::new(&geometry).unwrap(),
        geometry,

        _lock: lock,
    }))));
    let mut storage = vec![0; 4 * 4096];
    let offset = storage.as_ptr().align_offset(4096);
    let dst = &mut storage[offset..offset + 3 * 4096];
    let sums = records
        .read(root.key, 1, 1, true, &mut dst[..8192])
        .unwrap();
    assert_eq!(&dst[..4096], vec![22; 4096]);
    assert_eq!(&dst[4096..8192], vec![128; 4096]);
    assert_eq!(sums.pages, vec![record::checksum(&vec![22; 4096])]);
    assert_eq!(sums.row, Some(root.row_checksum));
    let sums = records.fill(tail.key, 1, 2, true, dst).unwrap();
    assert_eq!(&dst[..4096], vec![22; 4096]);
    assert_eq!(&dst[4096..8192], vec![33; 4096]);
    assert_eq!(&dst[8192..], vec![0; 4096]);
    assert_eq!(sums.pages.len(), 2);
    assert_eq!(sums.row, Some(tail.row_checksum));
    assert!(
        records
            .read(root.key, 2, 1, false, &mut dst[..4096])
            .is_err()
    );
    assert!(
        records
            .read(root.key, 0, 1, false, &mut dst[..12])
            .is_err()
    );
    // A damaged slice still serves the persisted checksum for the manager to verify.
    let path = directory.join(record::file_name(&root.key));
    let mut bytes = std::fs::read(&path).unwrap();
    bytes[root.page_segment as usize] ^= 1;
    std::fs::write(path, bytes).unwrap();
    let sums = records
        .read(root.key, 0, 1, false, &mut dst[..4096])
        .unwrap();
    assert_eq!(sums.pages, vec![record::checksum(&vec![11; 4096])]);
    assert_ne!(sums.pages[0], record::checksum(&dst[..4096]));
    drop(records);
    std::fs::remove_dir_all(directory).unwrap();
}

fn write_packed_v4(
    directory: &Path,
    geometry: &[CacheGeometry],
    tokens: u64,
    parent: Option<PrefixKey>,
    pages: &[&[u8]],
    row: Option<&[u8]>,
) -> Header {
    use crate::shared::{
        packed,
        wire::{PackedOffer, PackedUnit, packed_unit},
    };
    let first_page = parent.map_or(0, |p| p.consumed_tokens / 64);
    let mut units = Vec::new();
    let mut payload = Vec::new();
    for (i, data) in pages.iter().enumerate() {
        units.push(PackedUnit {
            kind: packed_unit::Kind::Page as i32,
            logical_index: first_page + i as u64,
            stored_rank: 0,
            replicas: Vec::new(),
            representation: packed_unit::Representation::Packet as i32,
            profile: vec![9; 32],
            original_length: 4096,
            stored_length: data.len() as u64,
            stored_crc: packed::crc32(data),
            original_crc: 100 + i as u32,
            raw_xxh3: 0,
        });
        payload.extend_from_slice(data);
    }
    if let Some(row_data) = row {
        units.push(PackedUnit {
            kind: packed_unit::Kind::Row as i32,
            logical_index: 0,
            stored_rank: 0,
            replicas: Vec::new(),
            representation: packed_unit::Representation::Packet as i32,
            profile: vec![9; 32],
            original_length: 4096,
            stored_length: row_data.len() as u64,
            stored_crc: packed::crc32(row_data),
            original_crc: 999,
            raw_xxh3: 0,
        });
        payload.extend_from_slice(row_data);
    }
    let header = Header::new(
        geometry,
        [1; 32],
        [2; 16],
        key(tokens),
        parent,
        [0; 16],
        pages.len() as u32,
        SystemTime::now(),
    )
    .unwrap()
    .with_packed(PackedOffer { first_page, units })
    .unwrap();
    let mut bytes = header.packed_metadata().unwrap();
    bytes.extend_from_slice(&payload);
    std::fs::write(directory.join(record::file_name(&header.key)), bytes).unwrap();
    header
}

#[test]
fn rank_records_read_and_fill_packed_v4_slices_chains_and_rejects_misuse() {
    let directory = std::env::temp_dir().join(format!(
        "selene-pool-records-v4-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&directory);
    std::fs::create_dir_all(&directory).unwrap();
    let geometry = vec![geometry(64, &[("kv", 4096)], 4096)];

    let root = write_packed_v4(
        &directory,
        &geometry,
        128,
        None,
        &[b"p0-root", b"p1-root-longer"],
        Some(b"row-root"),
    );
    let tail = write_packed_v4(
        &directory,
        &geometry,
        256,
        Some(root.key),
        &[b"p2-tail!", b"p3"],
        Some(b"row-tail-end"),
    );
    let lock = crate::testing::directory_lock(&directory).unwrap();
    let mut records = DeferredRecords(Arc::new(Mutex::new(Some(Records {
        directory: directory.clone(),
        identity: [1; 32],
        fingerprint: [2; 16],
        layout: Layout::new(&geometry).unwrap(),
        geometry: geometry.clone(),
        _lock: lock,
    }))));

    // Raw read must refuse a v4 packed record.
    let mut raw_buf = vec![0u8; 4096];
    assert!(records.read(root.key, 0, 1, false, &mut raw_buf).is_err());

    // Single-record packed page + row slice.
    let mut out = vec![0u8; b"p1-root-longer".len() + b"row-root".len()];
    let n = records.read_packed(root.key, 1, 1, true, &mut out).unwrap();
    assert_eq!(n, out.len());
    assert_eq!(&out, b"p1-root-longerrow-root");

    // Row-only packed read.
    let mut row_only = vec![0u8; b"row-tail-end".len()];
    let n = records
        .read_packed(tail.key, 2, 0, true, &mut row_only)
        .unwrap();
    assert_eq!(n, row_only.len());
    assert_eq!(&row_only, b"row-tail-end");

    // Multi-record chain spill across root page 1 + tail pages 0..1 + tail row.
    let expected = b"p1-root-longerp2-tail!p3row-tail-end";
    let mut chain_out = vec![0u8; expected.len()];
    let n = records
        .fill_packed(tail.key, 1, 3, true, &mut chain_out)
        .unwrap();
    assert_eq!(n, expected.len());
    assert_eq!(&chain_out, expected);

    // Truncated row on disk: page-only read succeeds, row read fails cleanly.
    let root_path = directory.join(record::file_name(&root.key));
    std::fs::OpenOptions::new()
        .write(true)
        .open(&root_path)
        .unwrap()
        .set_len(root.row_segment)
        .unwrap();
    let mut page_buf = vec![0u8; b"p0-root".len()];
    assert_eq!(
        records
            .read_packed(root.key, 0, 1, false, &mut page_buf)
            .unwrap(),
        page_buf.len()
    );
    assert_eq!(&page_buf, b"p0-root");
    let mut missing_row = vec![0u8; b"row-root".len()];
    assert!(
        records
            .read_packed(root.key, 2, 0, true, &mut missing_row)
            .is_err()
    );

    // Mixed v3 parent + v4 child: suffix fill touching only the v4 child succeeds,
    // while spanning into the v3 parent fails cleanly.
    let raw_parent = write(&directory, &geometry, 64, None, &[0xAA]);
    let v4_child = write_packed_v4(
        &directory,
        &geometry,
        192,
        Some(raw_parent.key),
        &[b"c1", b"c22"],
        Some(b"crow"),
    );
    let mut suffix = vec![0u8; b"c1c22crow".len()];
    assert_eq!(
        records
            .fill_packed(v4_child.key, 1, 2, true, &mut suffix)
            .unwrap(),
        suffix.len()
    );
    assert_eq!(&suffix, b"c1c22crow");
    // Requesting a row alongside a non-trailing page slice must be rejected.
    let mut bad_row_slice = vec![0u8; b"c1c22crow".len()];
    assert!(
        records
            .read_packed(v4_child.key, 0, 1, true, &mut bad_row_slice)
            .is_err()
    );
    let mut mixed_span = vec![0u8; 4096 + b"c1".len()];
    assert!(
        records
            .fill_packed(v4_child.key, 0, 2, false, &mut mixed_span)
            .is_err()
    );

    drop(records);
    std::fs::remove_dir_all(directory).unwrap();
}
