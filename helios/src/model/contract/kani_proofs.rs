/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use super::*;

#[kani::proof]
#[kani::unwind(16)]
fn state_view_containment_matches_wide_arithmetic() {
    let same_buffer: bool = kani::any();
    let outer = StateView {
        buffer: "state".into(),
        offset: kani::any(),
        stride: kani::any(),
        nbytes: kani::any(),
    };
    let inner = StateView {
        buffer: if same_buffer { "state" } else { "other" }.into(),
        offset: kani::any(),
        stride: kani::any(),
        nbytes: kani::any(),
    };
    let outer_end = outer.offset as u128 + outer.nbytes as u128;
    let inner_end = inner.offset as u128 + inner.nbytes as u128;
    let expected = same_buffer
        && outer.stride == inner.stride
        && outer.offset <= inner.offset
        && outer_end <= usize::MAX as u128
        && inner_end <= usize::MAX as u128
        && inner_end <= outer_end;
    assert_eq!(outer.contains(&inner), expected);
}

#[kani::proof]
#[kani::unwind(16)]
fn state_view_storage_validation_matches_wide_arithmetic() {
    use crate::execution::Dtype;
    let (dtype, element_bytes) = match kani::any::<u8>() % 8 {
        0 => (Dtype::Bool, 1u128),
        1 => (Dtype::Uint8, 1),
        2 => (Dtype::Float8E4m3fn, 1),
        3 => (Dtype::Float16, 2),
        4 => (Dtype::Bfloat16, 2),
        5 => (Dtype::Int32, 4),
        6 => (Dtype::Float32, 4),
        _ => (Dtype::Int64, 8),
    };
    let rows: usize = kani::any();
    let elements: usize = kani::any();
    let nbytes: usize = kani::any();
    let has_shape: bool = kani::any();
    let has_stride: bool = kani::any();
    let mut shape = vec![rows];
    let mut strides = vec![elements];
    if !has_shape {
        shape.clear();
    }
    if !has_stride {
        strides.clear();
    }
    let view = StateView {
        buffer: String::new(),
        offset: kani::any(),
        stride: kani::any(),
        nbytes: kani::any(),
    };
    let buffer = BufferDescriptor {
        name: String::new(),
        address: 4096,
        nbytes,
        dtype,
        shape,
        strides,
    };
    let expected = view.nbytes != 0
        && has_shape
        && has_stride
        && elements as u128 * element_bytes == view.stride as u128
        && view.offset as u128 + view.nbytes as u128 <= view.stride as u128
        && rows as u128 * view.stride as u128 <= nbytes as u128;
    assert_eq!(view.fits_storage(&buffer), expected);
}

#[kani::proof]
fn core_parameter_validation_enforces_finite_ordered_bounds() {
    let default_value: f32 = kani::any();
    let has_range: bool = kani::any();
    let min: f32 = kani::any();
    let max: f32 = kani::any();
    let empty_name: bool = kani::any();
    let parameter = CoreParameter {
        name: if empty_name { String::new() } else { "x".into() },
        default_value,
        range: has_range.then_some(CoreParameterRange { min, max }),
    };
    let expected = !empty_name
        && default_value.is_finite()
        && (!has_range
            || (min.is_finite()
                && max.is_finite()
                && min <= max
                && min <= default_value
                && default_value <= max));
    assert_eq!(parameter.validate().is_ok(), expected);
}

#[kani::proof]
fn core_parameter_resolution_produces_valid_canonical_value() {
    let default_value: f32 = kani::any();
    let has_range: bool = kani::any();
    let min: f32 = kani::any();
    let max: f32 = kani::any();
    let parameter = CoreParameter {
        name: "x".into(),
        default_value,
        range: has_range.then_some(CoreParameterRange { min, max }),
    };
    kani::assume(parameter.validate().is_ok());

    let requested: Option<f32> = if kani::any() {
        Some(kani::any())
    } else {
        None
    };
    match parameter.resolve_value(requested) {
        Ok(resolved) => {
            if let Some(value) = requested {
                assert!(value.is_finite());
            }
            assert!(resolved.is_finite());
            assert_ne!(resolved.to_bits(), (-0.0f32).to_bits());
            if let Some(range) = parameter.range {
                assert!(resolved >= range.min && resolved <= range.max);
            }
            assert!(parameter.validate_value(resolved));
        }
        Err(_) => {
            assert!(requested.is_some_and(|value| !value.is_finite()));
        }
    }
}

#[kani::proof]
#[kani::unwind(4)]
fn core_overlay_tensor_nbytes_matches_wide_arithmetic() {
    // 1. Full 64-bit overflow check on 2D element product (matches `output_readback_bytes`
    //    single-multiplier equivalence) and on 1D byte-length scaling across all item sizes.
    let a: usize = kani::any();
    let b: usize = kani::any();
    let wide_2d = (a as u128) * (b as u128);
    let expected_2d = (a > 0 && b > 0 && wide_2d <= usize::MAX as u128).then_some(wide_2d as usize);
    assert_eq!(checked_overlay_tensor_nbytes(&[a, b], 1), expected_2d);

    let shift: u32 = u32::from(kani::any::<u8>() % 4);
    let itemsize: usize = 1usize << shift;
    let wide_1d = (a as u128) << shift;
    let expected_1d = (a > 0 && wide_1d <= usize::MAX as u128).then_some(wide_1d as usize);
    assert_eq!(checked_overlay_tensor_nbytes(&[a], itemsize), expected_1d);

    // 2. Multi-rank (0D..=3D) zero-dim and product check across all valid item sizes.
    let d0: usize = usize::from(kani::any::<u8>());
    let d1: usize = usize::from(kani::any::<u8>());
    let d2: usize = usize::from(kani::any::<u8>());
    let rank: usize = usize::from(kani::any::<u8>() % 4);
    let raw = [d0, d1, d2];
    let shape = &raw[..rank];
    let mut prod = 1usize;
    let mut has_zero = false;
    for &dim in shape {
        if dim == 0 {
            has_zero = true;
        }
        prod *= dim;
    }
    let expected_nd = (!has_zero).then_some(prod << shift);
    assert_eq!(checked_overlay_tensor_nbytes(shape, itemsize), expected_nd);
}

#[kani::proof]
fn core_overlay_span_bounds_match_wide_arithmetic() {
    let overlay_offset: usize = kani::any();
    let overlay_nbytes: usize = kani::any();
    let tensor_offset: usize = kani::any();
    let tensor_nbytes: usize = kani::any();
    let scalar_offset: usize = kani::any();

    let overlay_end = overlay_offset as u128 + overlay_nbytes as u128;
    let expected_overlay = (overlay_nbytes > 0 && overlay_end <= usize::MAX as u128)
        .then_some(overlay_end as usize);
    assert_eq!(
        checked_overlay_span(overlay_offset, overlay_nbytes),
        expected_overlay
    );

    let tensor_end = tensor_offset as u128 + tensor_nbytes as u128;
    let expected_tensor = (tensor_nbytes > 0
        && tensor_end <= usize::MAX as u128
        && tensor_end <= overlay_nbytes as u128)
        .then_some(tensor_end as usize);
    assert_eq!(
        checked_overlay_member_span(tensor_offset, tensor_nbytes, overlay_nbytes),
        expected_tensor
    );

    let scalar_end = scalar_offset as u128 + 4u128;
    let expected_scalar = (scalar_end <= usize::MAX as u128
        && scalar_end <= overlay_nbytes as u128)
        .then_some(scalar_end as usize);
    assert_eq!(
        checked_overlay_member_span(scalar_offset, 4, overlay_nbytes),
        expected_scalar
    );
}

#[kani::proof]
#[kani::unwind(8)]
fn spans_pairwise_disjoint_matches_quadratic_oracle() {
    let s0: usize = kani::any();
    let e0: usize = kani::any();
    let s1: usize = kani::any();
    let e1: usize = kani::any();
    let s2: usize = kani::any();
    let e2: usize = kani::any();
    kani::assume(s0 < e0 && s1 < e1 && s2 < e2);

    let mut spans = [(s0, e0), (s1, e1), (s2, e2)];
    let expected = (e0 <= s1 || e1 <= s0) && (e0 <= s2 || e2 <= s0) && (e1 <= s2 || e2 <= s1);
    assert_eq!(spans_are_pairwise_disjoint(&mut spans), expected);
}

#[kani::proof]
#[kani::unwind(8)]
fn cross_overlay_spans_disjoint_matches_pairwise_buffer_oracle() {
    let buf0 = if kani::any::<bool>() { "a" } else { "b" };
    let buf1 = if kani::any::<bool>() { "a" } else { "b" };
    let buf2 = if kani::any::<bool>() { "a" } else { "b" };
    let s0: usize = kani::any();
    let e0: usize = kani::any();
    let s1: usize = kani::any();
    let e1: usize = kani::any();
    let s2: usize = kani::any();
    let e2: usize = kani::any();
    kani::assume(s0 < e0 && s1 < e1 && s2 < e2);

    let mut entries = [(buf0, s0, e0), (buf1, s1, e1), (buf2, s2, e2)];
    let pair_ok = |ba: &str, sa: usize, ea: usize, bb: &str, sb: usize, eb: usize| {
        ba != bb || ea <= sb || eb <= sa
    };
    let expected = pair_ok(buf0, s0, e0, buf1, s1, e1)
        && pair_ok(buf0, s0, e0, buf2, s2, e2)
        && pair_ok(buf1, s1, e1, buf2, s2, e2);
    assert_eq!(cross_overlay_spans_disjoint(&mut entries), expected);
}

#[kani::proof]
#[kani::unwind(8)]
fn fallback_cycle_detection_matches_exact_graph_oracle() {
    let decode = |raw: u8| -> Option<usize> {
        match raw % 4 {
            0 => None,
            1 => Some(0),
            2 => Some(1),
            _ => Some(2),
        }
    };
    let next = [
        decode(kani::any::<u8>()),
        decode(kani::any::<u8>()),
        decode(kani::any::<u8>()),
    ];

    // Exact cycle characterization on 3 nodes with out-degree <= 1:
    // self-loop, 2-cycle, or 3-cycle.
    let self_loop = next[0] == Some(0) || next[1] == Some(1) || next[2] == Some(2);
    let two_cycle = (next[0] == Some(1) && next[1] == Some(0))
        || (next[0] == Some(2) && next[2] == Some(0))
        || (next[1] == Some(2) && next[2] == Some(1));
    let three_cycle = (next[0] == Some(1) && next[1] == Some(2) && next[2] == Some(0))
        || (next[0] == Some(2) && next[2] == Some(1) && next[1] == Some(0));
    let has_cycle = self_loop || two_cycle || three_cycle;

    assert_eq!(fallback_graph_has_cycle(&next), has_cycle);
}
