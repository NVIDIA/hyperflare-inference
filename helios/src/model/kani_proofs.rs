/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use super::contract::*;
use super::*;
use crate::execution::TokenVector;

struct CompletionFixture {
    config: ModelConfig,
    graph: GraphContract,
    kind: GraphKind,
    record: CompletionRecord,
    _detached_vector: Option<TokenVector>,
}

fn completion_fixture(tokens_below_vocabulary: bool) -> CompletionFixture {
    let vocabulary: u32 = kani::any();
    kani::assume(vocabulary > 0);
    let lag: u32 = kani::any();
    let has_cursor: bool = kani::any();
    let speculative: bool = kani::any();
    let graph = GraphContract {
        graph: String::new(),
        kind: GraphOperation::Speculative,
        inputs: Vec::new(),
        state: Vec::new(),
        state_rows_per_request: 1,
        draft_cursor: has_cursor.then_some(CompletionCursor {
            state: StateView {
                buffer: String::new(),
                offset: 0,
                stride: 8,
                nbytes: 8,
            },
            lag_tokens: lag as usize,
        }),
        embedding_tables: Vec::new(),
        pending_token: None,
        tuned_bindings: Vec::new(),
        outputs: Vec::new(),
    };
    let len = usize::from(kani::any::<u8>());
    kani::assume(len <= 16);
    let raw_tokens: [i64; 16] = kani::any();
    if tokens_below_vocabulary {
        for token in raw_tokens {
            kani::assume(token < i64::from(vocabulary));
        }
    }
    let mut tokens = Vec::from(raw_tokens);
    tokens.truncate(len);
    let config = ModelConfig {
        completion_token_capacity: 16,
        max_top_logprobs: 0,
        logprob_token_id_capacity: 0,
        prepared_sequence_tokens: 1,
        contract: PreparedContract {
            version: 3,
            vocabulary: vocabulary as usize,
            input_vocabulary: vocabulary as usize,
            vision: VisionCapabilities::disabled(),
            cache: CacheContract {
                codec_layout: None,
                page_tokens: 64,
                regions: Vec::new(),
                page_tables: Vec::new(),
            },
            graphs: Vec::new(),
            frontend: FrontendContract {
                tools: None,
                reasoning: None,
                image_preparation: None,
                image_layout: None,
                rejected_tokens: Vec::new(),
                position_dimensions: 0,
                assistant_marker: String::new(),
                message_end_markers: Vec::new(),
                prefix_boundary: None,
                image_tokens: None,
                speech: None,
                reasoning_effort: None,
                encode: None,
                transcription: None,
            },
            core_parameters: Vec::new(),
            iteration_bounds: None,
            audio_input: Default::default(),
            step_audio_input: Default::default(),
        },
        identity: [0; 32],
        model_id: String::new(),
        limits: SchedulerLimits {
            request_slots: 1,
            max_active: 1,
            max_sequence_tokens: 1,
            prefill_chunk_size: 1,
            pages: 1,
            snapshots: 1,
        },
        eos_token_ids: Vec::new(),
        sampling_defaults: Default::default(),
        sampling_ranges: Default::default(),
        max_new_tokens: 1,
        speculative_widths: Vec::new(),
        speculative_fixed_width: None,
        speculative_token_capacity: 1,
        decode_weight_bytes: 0,
        device_pages: None,
    };
    let vector = TokenVector {
        tokens,
        model_reserved: kani::any(),
        draft_cache_consumed: kani::any(),
        emitted_count: 0,
        offered_drafts: 0,
        accepted_drafts: 0,
        copy_offered_mask: 0,
        verification_width: 1,
    };
    let mut record = CompletionRecord {
        status: kani::any(),
        token_id: kani::any(),
        consumed_tokens: kani::any(),
        vector: Some(vector),
        ..Default::default()
    };
    let detached_vector = if kani::any::<bool>() {
        record.vector.take()
    } else {
        None
    };
    let kind = if speculative {
        GraphKind::Speculative
    } else {
        GraphKind::Decode
    };
    CompletionFixture {
        config,
        graph,
        kind,
        record,
        _detached_vector: detached_vector,
    }
}

fn expected_cursor(fixture: &CompletionFixture) -> i64 {
    fixture.graph.draft_cursor.as_ref().map_or(-1, |cursor| {
        (i128::from(fixture.record.consumed_tokens) - cursor.lag_tokens as i128).max(0) as i64
    })
}

#[kani::proof]
#[kani::unwind(20)]
fn accepted_completions_meet_token_and_cursor_requirements() {
    let fixture = completion_fixture(false);
    let record = &fixture.record;
    if validate_completion(&fixture.config, &fixture.graph, fixture.kind, record).is_ok() {
        if record.status == 1 || record.status == 2 {
            assert!(record.token_id < fixture.config.contract.vocabulary as i64);
        }
        if let Some(vector) = &record.vector {
            assert_eq!(vector.model_reserved, -1);
            if matches!(fixture.kind, GraphKind::Speculative) && record.status != 3 {
                assert_eq!(vector.draft_cache_consumed, expected_cursor(&fixture));
            }
            let index = usize::from(kani::any::<u8>());
            if index < vector.tokens.len() {
                assert!(vector.tokens[index] < fixture.config.contract.vocabulary as i64);
            }
        }
    }
}

#[kani::proof]
#[kani::unwind(20)]
fn completions_meeting_token_and_cursor_requirements_are_accepted() {
    let fixture = completion_fixture(true);
    let record = &fixture.record;
    if record.status == 1 || record.status == 2 {
        kani::assume(record.token_id < fixture.config.contract.vocabulary as i64);
    }
    if let Some(vector) = &record.vector {
        kani::assume(vector.model_reserved == -1);
        if matches!(fixture.kind, GraphKind::Speculative) && record.status != 3 {
            kani::assume(vector.draft_cache_consumed == expected_cursor(&fixture));
        }
    }
    assert!(validate_completion(&fixture.config, &fixture.graph, fixture.kind, record).is_ok());
}

#[kani::proof]
fn output_readback_bytes_matches_wide_arithmetic_and_rejects_overflow() {
    let per_item_bytes: usize = kani::any();
    let batch_capacity: usize = kani::any();
    let wide = (per_item_bytes as u128) * (batch_capacity as u128);
    let expected = (per_item_bytes > 0 && batch_capacity > 0 && wide <= usize::MAX as u128)
        .then_some(wide as usize);
    assert_eq!(
        crate::execution::checked_output_readback_bytes(per_item_bytes, batch_capacity),
        expected
    );
}

#[kani::proof]
fn output_kind_canonical_layout_matches_wide_byte_arithmetic() {
    use crate::execution::Dtype;

    let kind = match kani::any::<u8>() % 11 {
        0 => OutputKind::ImageRgbU8,
        1 => OutputKind::ImageRgbaU8,
        2 => OutputKind::ImagePreviewRgbU8,
        3 => OutputKind::VideoRgbU8,
        4 => OutputKind::AudioPcmF32,
        5 => OutputKind::TextTokens,
        6 => OutputKind::Logprobs,
        7 => OutputKind::PromptLogprobs,
        8 => OutputKind::VideoNv12U8,
        9 => OutputKind::EmbeddingF32,
        _ => OutputKind::ScoreF32,
    };
    let dtype = match kani::any::<u8>() % 8 {
        0 => Dtype::Bool,
        1 => Dtype::Uint8,
        2 => Dtype::Float8E4m3fn,
        3 => Dtype::Int32,
        4 => Dtype::Int64,
        5 => Dtype::Float32,
        6 => Dtype::Float16,
        _ => Dtype::Bfloat16,
    };
    let batch_capacity = usize::from(kani::any::<u8>());
    let rate_hz: u32 = kani::any();
    let nbytes: usize = kani::any();
    let raw_shape: [usize; 5] = [
        usize::from(kani::any::<u8>()),
        usize::from(kani::any::<u16>()),
        usize::from(kani::any::<u16>()),
        usize::from(kani::any::<u8>()),
        usize::from(kani::any::<u8>()),
    ];
    let rank = usize::from(kani::any::<u8>() % 6);
    let shape = &raw_shape[..rank];

    let result = kind.validate_buffer_layout_inner(batch_capacity, dtype, shape, nbytes, rate_hz);
    let expected_per_item: Option<u128> =
        if batch_capacity == 0 || shape.first() != Some(&batch_capacity) {
            None
        } else {
            match kind {
                OutputKind::ImageRgbU8 | OutputKind::ImagePreviewRgbU8
                    if dtype == Dtype::Uint8
                        && rate_hz == 0
                        && shape.len() == 4
                        && shape[1] > 0
                        && shape[2] > 0
                        && shape[3] == 3 =>
                {
                    Some((shape[1] as u128) * (shape[2] as u128) * 3)
                }
                OutputKind::ImageRgbaU8
                    if dtype == Dtype::Uint8
                        && rate_hz == 0
                        && shape.len() == 4
                        && shape[1] > 0
                        && shape[2] > 0
                        && shape[3] == 4 =>
                {
                    Some((shape[1] as u128) * (shape[2] as u128) * 4)
                }
                OutputKind::VideoRgbU8
                    if dtype == Dtype::Uint8
                        && rate_hz > 0
                        && shape.len() == 5
                        && shape[1] > 0
                        && shape[2] > 0
                        && shape[3] > 0
                        && shape[4] == 3 =>
                {
                    Some((shape[1] as u128) * (shape[2] as u128) * (shape[3] as u128) * 3)
                }
                OutputKind::VideoNv12U8
                    if dtype == Dtype::Uint8
                        && rate_hz > 0
                        && shape.len() == 4
                        && shape[1] > 0
                        && shape[2] > 0
                        && shape[2] % 3 == 0
                        && shape[3] > 0
                        && shape[3] % 2 == 0 =>
                {
                    Some((shape[1] as u128) * (shape[2] as u128) * (shape[3] as u128))
                }
                OutputKind::AudioPcmF32
                    if dtype == Dtype::Float32
                        && rate_hz > 0
                        && shape.len() == 3
                        && shape[1] > 0
                        && shape[2] > 0 =>
                {
                    Some((shape[1] as u128) * (shape[2] as u128))
                }
                OutputKind::EmbeddingF32 | OutputKind::ScoreF32
                    if dtype == Dtype::Float32
                        && rate_hz == 0
                        && shape.len() == 2
                        && shape[1] > 0 =>
                {
                    Some(shape[1] as u128)
                }
                _ => None,
            }
        };
    let expected = expected_per_item
        .map(|elements| elements * (dtype.size() as u128) * (batch_capacity as u128))
        .filter(|&wide| wide <= usize::MAX as u128 && wide as usize == nbytes)
        .map(|wide| wide as usize);
    assert_eq!(result.ok(), expected);
    if result.is_ok() {
        assert!(!kind.uses_frame_telemetry());
        match kind {
            OutputKind::ImageRgbU8 | OutputKind::ImageRgbaU8 | OutputKind::ImagePreviewRgbU8 => {
                assert_eq!(
                    kind.image_dimensions(shape),
                    Some((shape[2] as u32, shape[1] as u32))
                );
            }
            OutputKind::VideoRgbU8 | OutputKind::AudioPcmF32 => {
                assert_eq!(kind.image_dimensions(shape), None);
                assert_eq!(kind.video_nv12_dimensions(shape), None);
            }
            OutputKind::VideoNv12U8 => {
                assert_eq!(kind.image_dimensions(shape), None);
                assert_eq!(
                    kind.video_nv12_dimensions(shape),
                    Some((shape[3] as u32, ((shape[2] / 3) * 2) as u32, shape[1] as u32))
                );
            }
            OutputKind::EmbeddingF32 | OutputKind::ScoreF32 => {
                assert_eq!(kind.image_dimensions(shape), None);
                assert_eq!(kind.video_nv12_dimensions(shape), None);
                assert_eq!(kind.encode_vector_dim(shape), Some(shape[1]));
            }
            OutputKind::TextTokens | OutputKind::Logprobs | OutputKind::PromptLogprobs => {
                unreachable!();
            }
        }
    }
}

#[kani::proof]
fn valid_encode_geometry_matches_wide_arithmetic() {
    let batch: usize = kani::any();
    let tokens: usize = kani::any();
    let packed: usize = kani::any();
    let max_batch: usize = kani::any();

    let rect = (batch as u128) * (tokens as u128);
    let eff_packed = if packed == 0 { rect } else { packed as u128 };
    let expected = batch >= 1
        && batch <= max_batch
        && tokens >= 1
        && tokens <= i32::MAX as usize
        && rect <= usize::MAX as u128
        && eff_packed >= batch as u128
        && eff_packed >= tokens as u128
        && eff_packed <= rect
        && eff_packed <= i32::MAX as u128;

    assert_eq!(
        crate::execution::valid_encode_geometry(batch, tokens, packed, max_batch),
        expected
    );
}

#[kani::proof]
fn iteration_bounds_validation_enforces_ordered_positive_step_range() {
    let bounds = IterationBounds {
        default_steps: kani::any(),
        min_steps: kani::any(),
        max_steps: kani::any(),
    };
    let expected = bounds.min_steps >= 1
        && bounds.min_steps <= bounds.default_steps
        && bounds.default_steps <= bounds.max_steps;
    assert_eq!(bounds.validate().is_ok(), expected);
}

#[kani::proof]
fn step_audio_capabilities_and_buffer_pair_match_wide_arithmetic() {
    use crate::execution::Dtype;
    let pick_dtype = || match kani::any::<u8>() & 7 {
        0 => Dtype::Bool,
        1 => Dtype::Uint8,
        2 => Dtype::Float8E4m3fn,
        3 => Dtype::Int32,
        4 => Dtype::Int64,
        5 => Dtype::Float32,
        6 => Dtype::Float16,
        _ => Dtype::Bfloat16,
    };

    // Unconstrained capability validation across full (u32, u8, usize) domain.
    let full_cap = crate::model::StepAudioCapabilities {
        sample_rate: kani::any(),
        channels: kani::any(),
        samples_per_step: kani::any(),
    };
    let full_disabled =
        full_cap.sample_rate == 0 && full_cap.channels == 0 && full_cap.samples_per_step == 0;
    let full_enabled = full_cap.sample_rate > 0
        && (1..=8).contains(&full_cap.channels)
        && full_cap.samples_per_step >= 16
        && full_cap.samples_per_step <= i32::MAX as usize;
    assert_eq!(full_cap.validate_inner().is_ok(), full_disabled || full_enabled);

    // Bounded-dimension symbolic proof for paired PCM + length buffer layout validation
    // (0..=255 covers disabled 0, sub-minimum 1..16, and valid >= 16 step widths).
    let cap = crate::model::StepAudioCapabilities {
        sample_rate: kani::any(),
        channels: kani::any(),
        samples_per_step: usize::from(kani::any::<u8>()),
    };
    let cap_enabled = cap.sample_rate > 0
        && (1..=8).contains(&cap.channels)
        && cap.samples_per_step >= 16;
    let frame_elems = (cap.channels as usize) * cap.samples_per_step;

    let request_capacity = usize::from(kani::any::<u8>() & 0x0f);
    let pcm_dtype = pick_dtype();
    let len_dtype = pick_dtype();
    let pcm_rank: usize = kani::any_where(|&r| r <= 3);
    let pcm_dims: [usize; 3] = [
        usize::from(kani::any::<u8>() & 0x0f),
        usize::from(kani::any::<u8>() & 0x0f),
        usize::from(kani::any::<u8>()),
    ];
    let pcm_shape = &pcm_dims[..pcm_rank];
    let pcm_nbytes: usize = kani::any();

    let len_rank: usize = kani::any_where(|&r| r <= 2);
    let len_dims: [usize; 2] = [
        usize::from(kani::any::<u8>() & 0x0f),
        usize::from(kani::any::<u8>() & 0x0f),
    ];
    let len_shape = &len_dims[..len_rank];
    let len_nbytes: usize = kani::any();

    let result = cap.validate_buffer_pair(
        request_capacity,
        pcm_dtype,
        pcm_shape,
        pcm_nbytes,
        len_dtype,
        len_shape,
        len_nbytes,
    );

    let valid_pcm_rows = match pcm_shape {
        &[rows, ch, s_in]
            if rows >= request_capacity
                && ch == cap.channels as usize
                && s_in == cap.samples_per_step =>
        {
            Some(rows)
        }
        &[rows, flat] if rows >= request_capacity && flat == frame_elems => Some(rows),
        _ => None,
    };
    let valid_len_rows = match len_shape {
        &[rows] | &[rows, 1] if rows >= request_capacity => Some(rows),
        _ => None,
    };
    let expected_pair_valid = cap_enabled
        && request_capacity > 0
        && pcm_dtype == Dtype::Float32
        && matches!(len_dtype, Dtype::Int32 | Dtype::Int64)
        && valid_pcm_rows.is_some_and(|rows| pcm_nbytes >= rows * frame_elems * 4)
        && valid_len_rows.is_some_and(|rows| len_nbytes >= rows * len_dtype.size());

    assert_eq!(result.is_ok(), expected_pair_valid);

    // Explicit byte-extent overflow rejection at 64-bit usize boundary.
    let big_cap = crate::model::StepAudioCapabilities {
        sample_rate: 24_000,
        channels: 8,
        samples_per_step: i32::MAX as usize,
    };
    let overflow_rows = (usize::MAX / (8 * (i32::MAX as usize) * 4)) + 1;
    assert!(
        big_cap
            .validate_buffer_pair(
                1,
                Dtype::Float32,
                &[overflow_rows, 8, i32::MAX as usize],
                usize::MAX,
                Dtype::Int32,
                &[overflow_rows],
                usize::MAX,
            )
            .is_err()
    );
}
