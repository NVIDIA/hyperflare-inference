/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Exact little-endian CPU tensor records for bounded prepared-input storage.

use super::{ImageGeometry, ProcessedImages};
use crate::Result;

impl ProcessedImages {
    /// Concatenates CPU image batches while preserving view sequence boundaries.
    pub fn append(&mut self, mut images: Self) {
        if self.cu_seqlens.is_empty() {
            self.cu_seqlens.push(0);
        }
        let offset = *self.cu_seqlens.last().unwrap();
        self.cu_seqlens
            .extend(images.cu_seqlens.into_iter().skip(1).map(|n| n + offset));
        self.geometry.append(&mut images.geometry);
        self.pixel_values.append(&mut images.pixel_values);
        self.position_ids.append(&mut images.position_ids);
        self.interpolation_indices
            .append(&mut images.interpolation_indices);
        self.interpolation_weights
            .append(&mut images.interpolation_weights);
        if images.cu_window_seqlens.len() > 1 {
            if self.cu_window_seqlens.is_empty() {
                self.cu_window_seqlens.push(0);
            }
            let window_offset = *self.cu_window_seqlens.last().unwrap();
            self.cu_window_seqlens.extend(
                images
                    .cu_window_seqlens
                    .into_iter()
                    .skip(1)
                    .map(|n| n + window_offset),
            );
        }
        let patch_offset = self.reverse_index.len() as i64;
        self.reverse_index
            .extend(images.reverse_index.into_iter().map(|n| n + patch_offset));
    }

    pub fn encoded_len(&self) -> Result<usize> {
        [
            (self.geometry.len(), 56usize),
            (self.pixel_values.len(), 4),
            (self.position_ids.len(), 16),
            (self.interpolation_indices.len(), 32),
            (self.interpolation_weights.len(), 16),
            (self.cu_seqlens.len(), 4),
            (self.cu_window_seqlens.len(), 4),
            (self.reverse_index.len(), 8),
        ]
        .into_iter()
        .try_fold(9usize + 8 * 8, |total, (count, width)| {
            count
                .checked_mul(width)
                .and_then(|bytes| total.checked_add(bytes))
                .ok_or_else(|| "prepared image serialized extent overflows".into())
        })
    }

    pub fn encode(&self) -> Result<Vec<u8>> {
        let mut out = Vec::with_capacity(self.encoded_len()?);
        self.write_encoded(|bytes| out.extend_from_slice(bytes));
        Ok(out)
    }

    fn write_encoded(&self, mut write: impl FnMut(&[u8])) {
        write(b"FLAREIMG\x02");
        let count = |write: &mut dyn FnMut(&[u8]), n: usize| write(&(n as u64).to_le_bytes());
        count(&mut write, self.geometry.len());
        for g in &self.geometry {
            for n in [g.height, g.width, g.patches, g.tokens] {
                count(&mut write, n);
            }
            for n in g.grid_thw {
                write(&n.to_le_bytes());
            }
        }
        count(&mut write, self.pixel_values.len());
        for n in &self.pixel_values {
            write(&n.to_le_bytes());
        }
        count(&mut write, self.position_ids.len());
        for n in self.position_ids.iter().flatten() {
            write(&n.to_le_bytes());
        }
        count(&mut write, self.interpolation_indices.len());
        for n in self.interpolation_indices.iter().flatten() {
            write(&n.to_le_bytes());
        }
        count(&mut write, self.interpolation_weights.len());
        for n in self.interpolation_weights.iter().flatten() {
            write(&n.to_le_bytes());
        }
        count(&mut write, self.cu_seqlens.len());
        for n in &self.cu_seqlens {
            write(&n.to_le_bytes());
        }
        count(&mut write, self.cu_window_seqlens.len());
        for n in &self.cu_window_seqlens {
            write(&n.to_le_bytes());
        }
        count(&mut write, self.reverse_index.len());
        for n in &self.reverse_index {
            write(&n.to_le_bytes());
        }
    }

    pub fn decode(bytes: &[u8]) -> Result<Self> {
        let mut reader = Reader(bytes);
        let version = match reader.take(9)? {
            b"FLAREIMG\x01" => 1u8,
            b"FLAREIMG\x02" => 2u8,
            _ => return Err("invalid prepared image record version".into()),
        };
        let count = reader.count(56)?;
        let mut geometry = Vec::with_capacity(count);
        for _ in 0..count {
            let [height, width, patches, tokens] = [
                reader.usize()?,
                reader.usize()?,
                reader.usize()?,
                reader.usize()?,
            ];
            let grid_thw = [reader.i64()?, reader.i64()?, reader.i64()?];
            geometry.push(ImageGeometry {
                height,
                width,
                patches,
                tokens,
                grid_thw,
            });
        }
        let count = reader.count(4)?;
        let mut pixel_values = Vec::with_capacity(count);
        for _ in 0..count {
            pixel_values.push(reader.f32()?);
        }
        let count = reader.count(16)?;
        let mut position_ids = Vec::with_capacity(count);
        for _ in 0..count {
            position_ids.push([reader.i64()?, reader.i64()?]);
        }
        let count = reader.count(32)?;
        let mut interpolation_indices = Vec::with_capacity(count);
        for _ in 0..count {
            interpolation_indices.push([
                reader.i64()?,
                reader.i64()?,
                reader.i64()?,
                reader.i64()?,
            ]);
        }
        let count = reader.count(16)?;
        let mut interpolation_weights = Vec::with_capacity(count);
        for _ in 0..count {
            interpolation_weights.push([
                reader.f32()?,
                reader.f32()?,
                reader.f32()?,
                reader.f32()?,
            ]);
        }
        let count = reader.count(4)?;
        let mut cu_seqlens = Vec::with_capacity(count);
        for _ in 0..count {
            cu_seqlens.push(i32::from_le_bytes(reader.take(4)?.try_into().unwrap()));
        }
        let (cu_window_seqlens, reverse_index) = if version == 2 {
            let count = reader.count(4)?;
            let mut cu_window_seqlens = Vec::with_capacity(count);
            for _ in 0..count {
                cu_window_seqlens.push(i32::from_le_bytes(reader.take(4)?.try_into().unwrap()));
            }
            let count = reader.count(8)?;
            let mut reverse_index = Vec::with_capacity(count);
            for _ in 0..count {
                reverse_index.push(reader.i64()?);
            }
            (cu_window_seqlens, reverse_index)
        } else {
            (Vec::new(), Vec::new())
        };
        if !reader.0.is_empty() {
            return Err("trailing prepared image record bytes".into());
        }
        Ok(Self {
            geometry,
            pixel_values,
            position_ids,
            interpolation_indices,
            interpolation_weights,
            cu_seqlens,
            cu_window_seqlens,
            reverse_index,
        })
    }
}

struct Reader<'a>(&'a [u8]);
impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let result = self.0.get(..n).ok_or("truncated prepared image record")?;
        self.0 = &self.0[n..];
        Ok(result)
    }
    fn usize(&mut self) -> Result<usize> {
        usize::try_from(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
            .map_err(|_| "prepared image extent exceeds address space".into())
    }
    fn count(&mut self, width: usize) -> Result<usize> {
        let n = self.usize()?;
        if n > self.0.len() / width {
            return Err("truncated prepared image extent".into());
        }
        Ok(n)
    }
    fn i64(&mut self) -> Result<i64> {
        Ok(i64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn f32(&mut self) -> Result<f32> {
        Ok(f32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_without_windows() -> ProcessedImages {
        ProcessedImages {
            geometry: vec![ImageGeometry {
                height: 28,
                width: 56,
                patches: 8,
                tokens: 2,
                grid_thw: [1, 2, 4],
            }],
            pixel_values: vec![-0.5, 0.0, 0.25, 1.0],
            position_ids: vec![[0, 0], [0, 1]],
            interpolation_indices: vec![[0, 1, 32, 33]],
            interpolation_weights: vec![[0.25, 0.25, 0.25, 0.25]],
            cu_seqlens: vec![0, 8],
            cu_window_seqlens: Vec::new(),
            reverse_index: Vec::new(),
        }
    }

    fn encode_v1(images: &ProcessedImages) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"FLAREIMG\x01");
        out.extend_from_slice(&(images.geometry.len() as u64).to_le_bytes());
        for g in &images.geometry {
            for n in [g.height, g.width, g.patches, g.tokens] {
                out.extend_from_slice(&(n as u64).to_le_bytes());
            }
            for n in g.grid_thw {
                out.extend_from_slice(&n.to_le_bytes());
            }
        }
        out.extend_from_slice(&(images.pixel_values.len() as u64).to_le_bytes());
        for n in &images.pixel_values {
            out.extend_from_slice(&n.to_le_bytes());
        }
        out.extend_from_slice(&(images.position_ids.len() as u64).to_le_bytes());
        for n in images.position_ids.iter().flatten() {
            out.extend_from_slice(&n.to_le_bytes());
        }
        out.extend_from_slice(&(images.interpolation_indices.len() as u64).to_le_bytes());
        for n in images.interpolation_indices.iter().flatten() {
            out.extend_from_slice(&n.to_le_bytes());
        }
        out.extend_from_slice(&(images.interpolation_weights.len() as u64).to_le_bytes());
        for n in images.interpolation_weights.iter().flatten() {
            out.extend_from_slice(&n.to_le_bytes());
        }
        out.extend_from_slice(&(images.cu_seqlens.len() as u64).to_le_bytes());
        for n in &images.cu_seqlens {
            out.extend_from_slice(&n.to_le_bytes());
        }
        out
    }

    #[test]
    fn version_2_record_round_trips_and_rejects_bad_headers() {
        let mut sample = sample_without_windows();
        sample.cu_window_seqlens = vec![0, 4, 8];
        sample.reverse_index = (0..8).rev().collect();
        let encoded = sample.encode().unwrap();
        assert_eq!(&encoded[..9], b"FLAREIMG\x02");
        assert_eq!(encoded.len(), sample.encoded_len().unwrap());
        let decoded = ProcessedImages::decode(&encoded).unwrap();
        assert_eq!(decoded.geometry, sample.geometry);
        assert_eq!(decoded.pixel_values, sample.pixel_values);
        assert_eq!(decoded.position_ids, sample.position_ids);
        assert_eq!(decoded.interpolation_indices, sample.interpolation_indices);
        assert_eq!(decoded.interpolation_weights, sample.interpolation_weights);
        assert_eq!(decoded.cu_seqlens, sample.cu_seqlens);
        assert_eq!(decoded.cu_window_seqlens, sample.cu_window_seqlens);
        assert_eq!(decoded.reverse_index, sample.reverse_index);
        for bad_header in [b"FLAREIMG\x00", b"FLAREIMG\x03", b"FLAREIMG\xff", b"BADMAGIC\x02"] {
            let mut altered = encoded.clone();
            altered[..9].copy_from_slice(bad_header);
            assert!(ProcessedImages::decode(&altered).is_err());
        }
        let mut trailing = encoded.clone();
        trailing.push(0);
        assert!(ProcessedImages::decode(&trailing).is_err());
    }

    #[test]
    fn version_1_record_decodes_with_empty_window_vectors_and_rejects_trailing_bytes() {
        let sample = sample_without_windows();
        let v1 = encode_v1(&sample);
        let v2 = sample.encode().unwrap();
        assert_eq!(&v2[..9], b"FLAREIMG\x02");
        assert_eq!(&v1[9..], &v2[9..v2.len() - 16]);
        assert_eq!(&v2[v2.len() - 16..], &[0u8; 16]);

        let decoded = ProcessedImages::decode(&v1).unwrap();
        assert_eq!(decoded.geometry, sample.geometry);
        assert_eq!(decoded.pixel_values, sample.pixel_values);
        assert_eq!(decoded.position_ids, sample.position_ids);
        assert_eq!(decoded.interpolation_indices, sample.interpolation_indices);
        assert_eq!(decoded.interpolation_weights, sample.interpolation_weights);
        assert_eq!(decoded.cu_seqlens, sample.cu_seqlens);
        assert!(decoded.cu_window_seqlens.is_empty());
        assert_eq!(decoded.cu_window_seqlens.capacity(), 0);
        assert!(decoded.reverse_index.is_empty());
        assert_eq!(decoded.reverse_index.capacity(), 0);

        for end in 0..v1.len() {
            assert!(ProcessedImages::decode(&v1[..end]).is_err());
        }
        let mut trailing = v1.clone();
        trailing.push(0);
        assert!(ProcessedImages::decode(&trailing).is_err());
        let mut v1_with_v2_tail = v1;
        v1_with_v2_tail.extend_from_slice(&[0u8; 16]);
        assert!(ProcessedImages::decode(&v1_with_v2_tail).is_err());
    }
}
