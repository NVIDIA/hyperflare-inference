/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use super::*;

const TOKEN_BOUND: usize = 16;

#[kani::proof]
#[kani::unwind(20)]
fn completion_vector_validation_is_safe_and_sound() {
    let len = usize::from(kani::any::<u8>());
    kani::assume(len <= TOKEN_BOUND);
    let raw_tokens: [i64; TOKEN_BOUND] = kani::any();
    let mut tokens = Vec::from(raw_tokens);
    tokens.truncate(len);
    let vector = TokenVector {
        emitted_count: kani::any(),
        offered_drafts: kani::any(),
        accepted_drafts: kani::any(),
        copy_offered_mask: kani::any(),
        model_reserved: kani::any(),
        draft_cache_consumed: kani::any(),
        verification_width: kani::any(),
        tokens,
    };
    let mut record = CompletionRecord {
        status: kani::any(),
        token_id: kani::any(),
        vector: Some(vector),
        ..Default::default()
    };
    let _detached_vector = if kani::any::<bool>() {
        record.vector.take()
    } else {
        None
    };
    let accepted = record.validate_vector().is_ok();
    if accepted && record.status != 0 {
        if let Some(vector) = &record.vector {
            assert!((1..=len as i64).contains(&vector.verification_width));
            assert!((0..=vector.verification_width).contains(&vector.emitted_count));
            assert!((0..vector.verification_width).contains(&vector.offered_drafts));
            assert!(vector.accepted_drafts >= vector.emitted_count.saturating_sub(1).max(0));
            assert!(vector.accepted_drafts <= vector.emitted_count);
            assert!(vector.accepted_drafts <= vector.offered_drafts);
            assert!(vector.copy_offered_mask >= 0);
            let provenance_bits = vector.offered_drafts.min(63) as u32;
            assert_eq!((vector.copy_offered_mask as u64) >> provenance_bits, 0);
            assert!(vector.draft_cache_consumed >= -1);
            let emitted = vector.emitted_count as usize;
            let index = usize::from(kani::any::<u8>());
            if index < len {
                if index < emitted {
                    assert!((0..=u32::MAX as i64).contains(&vector.tokens[index]));
                } else {
                    assert_eq!(vector.tokens[index], -1);
                }
            }
            assert_eq!(
                record.token_id,
                if emitted == 0 {
                    -1
                } else {
                    vector.tokens[emitted - 1]
                }
            );
            assert!(record.status != 3 || emitted == 0);
        }
    }
}

#[kani::proof]
#[kani::unwind(20)]
fn well_formed_completion_vectors_are_accepted() {
    let len = usize::from(kani::any::<u8>());
    let width: u8 = kani::any();
    let emitted: u8 = kani::any();
    let offered: u8 = kani::any();
    let accepted: u8 = kani::any();
    kani::assume((1..=16).contains(&len));
    kani::assume(width > 0 && usize::from(width) <= len);
    kani::assume(emitted <= width && offered < width);
    kani::assume(accepted <= emitted && accepted <= offered);
    kani::assume(accepted >= emitted.saturating_sub(1));
    let copy_mask: i64 = kani::any();
    kani::assume(copy_mask >= 0);
    kani::assume((copy_mask as u64) >> offered.min(63) == 0);
    let raw_tokens: [u32; 16] = kani::any();
    let mut token_storage = [-1; 16];
    for index in 0..16 {
        if index < usize::from(emitted) {
            token_storage[index] = i64::from(raw_tokens[index]);
        }
    }
    let mut tokens = Vec::from(token_storage);
    tokens.truncate(len);
    let record = CompletionRecord {
        status: 1,
        token_id: if emitted == 0 {
            -1
        } else {
            tokens[usize::from(emitted) - 1]
        },
        vector: Some(TokenVector {
            emitted_count: i64::from(emitted),
            offered_drafts: i64::from(offered),
            accepted_drafts: i64::from(accepted),
            copy_offered_mask: copy_mask,
            verification_width: i64::from(width),
            tokens,
            model_reserved: -1,
            draft_cache_consumed: 0,
        }),
        ..Default::default()
    };
    assert!(record.validate_vector().is_ok());
    kani::cover!(
        len == 8 && width == 8 && emitted == 8,
        "eight-token completion"
    );
    kani::cover!(
        len == 16 && width == 16 && emitted == 16,
        "sixteen-token completion"
    );
}

#[kani::proof]
#[kani::unwind(66)]
fn completion_copy_mask_boundary_matches_signed_mask_domain() {
    let offered = if kani::any::<bool>() { 63 } else { 64 };
    let copy_mask: i64 = kani::any();
    let token = i64::from(kani::any::<u32>());
    let accepted: u8 = kani::any();
    kani::assume(accepted <= 1);
    let mut tokens = vec![-1; 65];
    tokens[0] = token;
    let record = CompletionRecord {
        status: 1,
        token_id: token,
        vector: Some(TokenVector {
            emitted_count: 1,
            offered_drafts: offered,
            accepted_drafts: i64::from(accepted),
            copy_offered_mask: copy_mask,
            model_reserved: -1,
            draft_cache_consumed: 0,
            verification_width: offered + 1,
            tokens,
        }),
        ..Default::default()
    };
    assert_eq!(record.validate_vector().is_ok(), copy_mask >= 0);
    kani::cover!(
        offered == 63 && copy_mask == i64::MAX,
        "63 offered drafts with all provenance bits set"
    );
    kani::cover!(
        offered == 64 && copy_mask == i64::MAX,
        "64 offered drafts with all provenance bits set"
    );
}

const DRAFT_BOUND: usize = 4;

#[kani::proof]
#[kani::unwind(8)]
fn draft_tokens_validation_is_safe_and_sound() {
    let row_len = usize::from(kani::any::<u8>());
    kani::assume(row_len <= DRAFT_BOUND);
    let vec_len = usize::from(kani::any::<u8>());
    kani::assume(vec_len <= DRAFT_BOUND + 1);
    let raw_row: [i64; DRAFT_BOUND] = kani::any();
    let mut row = Vec::from(raw_row);
    row.truncate(row_len);

    let has_vector: bool = kani::any();
    let vector = if has_vector {
        let mut tokens = Vec::from([-1_i64; DRAFT_BOUND + 1]);
        tokens.truncate(vec_len);
        Some(TokenVector {
            tokens,
            ..Default::default()
        })
    } else {
        None
    };
    let record = CompletionRecord {
        status: kani::any(),
        vector,
        ..Default::default()
    };

    let mismatched_slots: bool = kani::any();
    let rows_one = [row];
    let rows_two = [Vec::new(), Vec::new()];
    let rows: &[Vec<i64>] = if mismatched_slots { &rows_two } else { &rows_one };
    let records = [record];

    let accepted = validate_draft_tokens(rows, &records).is_ok();
    let active_decode_rec = records[0].status == 1 && records[0].vector.is_some();
    kani::cover!(accepted && active_decode_rec, "active decode row accepted");
    kani::cover!(!accepted && mismatched_slots, "mismatched slot count rejected");
    kani::cover!(!accepted && !mismatched_slots, "malformed draft row rejected");
    if accepted {
        assert!(!mismatched_slots);
        assert_eq!(rows.len(), records.len());
        let rec = &records[0];
        let row = &rows[0];
        if let Some(vector) = &rec.vector {
            assert_eq!(row.len() + 1, vector.tokens.len());
        }
        let active_decode = rec.status == 1 && rec.vector.is_some();
        let i = usize::from(kani::any::<u8>());
        let j = usize::from(kani::any::<u8>());
        if i < row.len() {
            if !active_decode {
                assert_eq!(row[i], -1);
            } else {
                assert!(row[i] == -1 || (0..=u32::MAX as i64).contains(&row[i]));
                if j > i && j < row.len() && row[i] == -1 {
                    assert_eq!(row[j], -1);
                }
            }
        }
    }
}

#[kani::proof]
#[kani::unwind(8)]
fn well_formed_draft_tokens_are_accepted() {
    let width = usize::from(kani::any::<u8>());
    let prefix = usize::from(kani::any::<u8>());
    kani::assume((1..=DRAFT_BOUND).contains(&width));
    kani::assume(prefix <= width);
    let raw_tokens: [u32; DRAFT_BOUND] = kani::any();
    let mut storage = [-1_i64; DRAFT_BOUND];
    for idx in 0..DRAFT_BOUND {
        if idx < prefix {
            storage[idx] = i64::from(raw_tokens[idx]);
        }
    }
    let mut row = Vec::from(storage);
    row.truncate(width);
    let mut inactive_row = Vec::from([-1_i64; DRAFT_BOUND]);
    inactive_row.truncate(width);
    let mut vec_tokens = Vec::from([-1_i64; DRAFT_BOUND + 1]);
    vec_tokens.truncate(width + 1);
    let active_record = CompletionRecord {
        status: 1,
        vector: Some(TokenVector {
            tokens: vec_tokens,
            ..Default::default()
        }),
        ..Default::default()
    };
    let inactive_record = CompletionRecord {
        status: 0,
        vector: None,
        ..Default::default()
    };
    let rows = [row, inactive_row];
    let records = [active_record, inactive_record];
    assert!(validate_draft_tokens(&rows, &records).is_ok());
    kani::cover!(width == 4 && prefix == 4, "full four-draft active decode row");
    kani::cover!(width == 4 && prefix == 2, "partial two-draft active decode row");
    kani::cover!(width == 4 && prefix == 0, "empty all-sentinel active decode row");
}
