/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Expand `<image>./</image>` sentinels into thumbnail + slice grids and 3-axis canvas M-RoPE positions.

use std::ops::Range;

use crate::{
    Result,
    cache::ConditioningEvent,
    frontend::{
        Frontend, RenderedPrompt,
        images::{
            ImageDescription, ImageProcessor, sliced_canvas::SlicedCanvasPlan,
            video::VideoFramingKind,
        },
    },
    model::{PreparedInput, PromptData, contract::ImageTokenLayout},
};

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ResolvedTokens {
    image_id: u32,
    video_id: Option<u32>,
    start_id: u32,
    end_id: u32,
    slice_start_id: u32,
    slice_end_id: u32,
    image_id_bounds: Option<(u32, u32)>,
    newline_ids: Vec<u32>,
    bare_placeholder: Vec<u32>,
    paren_placeholder: Vec<u32>,
    paren_video_placeholder: Option<Vec<u32>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PlaceholderKind {
    Image,
    Video,
}

fn single_token(frontend: &Frontend, text: &str, label: &str) -> Result<u32> {
    let ids = frontend.encode(text, false)?;
    let [id] = ids.as_slice() else {
        return Err(format!("sliced-canvas {label} ({text:?}) must encode to one token").into());
    };
    Ok(*id)
}

pub(crate) fn resolve_tokens(
    frontend: &Frontend,
    processor: &ImageProcessor,
    image_tokens: Option<&ImageTokenLayout>,
) -> Result<ResolvedTokens> {
    let settings = processor
        .sliced_canvas()
        .ok_or("sliced-canvas image layout requires sliced-canvas image settings")?
        .settings();
    let image_id = single_token(frontend, &settings.image_token, "image_token")?;
    let start_id = single_token(frontend, &settings.image_start_token, "image_start_token")?;
    let end_id = single_token(frontend, &settings.image_end_token, "image_end_token")?;
    let slice_start_id = single_token(frontend, &settings.slice_start_token, "slice_start_token")?;
    let slice_end_id = single_token(frontend, &settings.slice_end_token, "slice_end_token")?;

    let image_id_bounds = if settings.image_id_start_token.is_empty() {
        None
    } else {
        Some((
            single_token(frontend, &settings.image_id_start_token, "image_id_start_token")?,
            single_token(frontend, &settings.image_id_end_token, "image_id_end_token")?,
        ))
    };

    if let Some(layout) = image_tokens {
        if layout.feature_token != image_id {
            return Err(format!(
                "sliced-canvas image_token ID ({image_id}) differs from declared frontend.image_tokens.feature_token ({})",
                layout.feature_token
            )
            .into());
        }
        if layout.span.is_some() {
            return Err(
                "sliced-canvas image layout does not support declared frontend.image_tokens.span"
                    .into(),
            );
        }
    }

    let newline_ids = frontend.encode("\n", false)?;
    if newline_ids.is_empty() {
        return Err("sliced-canvas layout requires a non-empty newline token encoding".into());
    }
    let bare_placeholder = frontend.encode(&settings.placeholder_text, false)?;
    let paren_placeholder =
        frontend.encode(&format!("({})", settings.placeholder_text), false)?;
    if bare_placeholder.is_empty() || paren_placeholder.is_empty() {
        return Err("sliced-canvas placeholder_text produced zero tokens".into());
    }

    let mut video_id = None;
    let mut paren_video_placeholder = None;
    if let Some(vid_tok) = image_tokens.and_then(|l| l.video_feature_token) {
        if vid_tok == image_id {
            return Err(format!(
                "sliced-canvas frontend.image_tokens.video_feature_token ({vid_tok}) must differ from feature_token ({image_id})"
            )
            .into());
        }
        if vid_tok == start_id
            || vid_tok == end_id
            || vid_tok == slice_start_id
            || vid_tok == slice_end_id
            || image_id_bounds.is_some_and(|(s, e)| vid_tok == s || vid_tok == e)
            || bare_placeholder.contains(&vid_tok)
            || paren_placeholder.contains(&vid_tok)
        {
            return Err(
                "sliced-canvas video_feature_token collides with image or slice delimiter tokens"
                    .into(),
            );
        }
        let vid_spelling = frontend.decode(&[vid_tok], false)?;
        if vid_spelling.is_empty() {
            return Err("sliced-canvas video_feature_token decoded to empty text".into());
        }
        let paren_vid = frontend.encode(&format!("({vid_spelling})"), false)?;
        if paren_vid.contains(&vid_tok) && paren_vid.len() > 1 {
            paren_video_placeholder = Some(paren_vid);
        }
        video_id = Some(vid_tok);
    }

    Ok(ResolvedTokens {
        image_id,
        video_id,
        start_id,
        end_id,
        slice_start_id,
        slice_end_id,
        image_id_bounds,
        newline_ids,
        bare_placeholder,
        paren_placeholder,
        paren_video_placeholder,
    })
}

fn match_placeholder(
    tokens: &[u32],
    idx: usize,
    resolved: &ResolvedTokens,
) -> Option<(usize, PlaceholderKind)> {
    if tokens[idx..].starts_with(&resolved.paren_placeholder) {
        Some((resolved.paren_placeholder.len(), PlaceholderKind::Image))
    } else if tokens[idx..].starts_with(&resolved.bare_placeholder) {
        Some((resolved.bare_placeholder.len(), PlaceholderKind::Image))
    } else if let Some(paren_vid) = resolved.paren_video_placeholder.as_ref()
        && tokens[idx..].starts_with(paren_vid)
    {
        Some((paren_vid.len(), PlaceholderKind::Video))
    } else if resolved.video_id == Some(tokens[idx]) {
        Some((1, PlaceholderKind::Video))
    } else {
        None
    }
}

fn is_structural_token(id: u32, resolved: &ResolvedTokens) -> bool {
    id == resolved.start_id
        || id == resolved.end_id
        || id == resolved.slice_start_id
        || id == resolved.slice_end_id
}

#[derive(Clone, Debug)]
struct EmittedGroup {
    /// Index of `<image>` opening the thumbnail.
    im_start_pos: usize,
    /// Range of thumbnail visual `<unk>` tokens (`[t_bs .. t_be)`).
    thumb_range: Range<usize>,
    /// LLM grid `(llm_th, llm_tw)` of the thumbnail.
    thumb_llm_grid: (usize, usize),
    /// Slice visual token ranges `([s_bs .. s_be), ...)` in row-major order.
    slices: Vec<Range<usize>>,
    rows: usize,
    cols: usize,
    /// LLM grid `(llm_sh, llm_sw)` of each slice.
    slice_llm_grid: (usize, usize),
}

fn linspace_round(canvas_extent: usize, points: usize) -> Vec<i64> {
    if points == 0 {
        return Vec::new();
    }
    if points == 1 {
        return vec![0];
    }
    let step = ((canvas_extent - 1) as f32) / ((points - 1) as f32);
    (0..points)
        .map(|i| ((i as f32) * step).round_ties_even() as i64)
        .collect()
}

fn group_end_pos(tokens: &[u32], group: &EmittedGroup, resolved: &ResolvedTokens) -> usize {
    match group.slices.last() {
        Some(last_slice) => {
            let end = last_slice.end;
            if tokens.get(end) == Some(&resolved.slice_end_id) {
                end + 1
            } else {
                end
            }
        }
        None => {
            let end = group.thumb_range.end;
            if tokens.get(end) == Some(&resolved.end_id) {
                end + 1
            } else {
                end
            }
        }
    }
}

fn is_tight_gap(
    tokens: &[u32],
    prev: &EmittedGroup,
    next: &EmittedGroup,
    resolved: &ResolvedTokens,
) -> bool {
    let ge = group_end_pos(tokens, prev, resolved);
    let ns = next.im_start_pos;
    if ns < ge {
        return false;
    }
    tokens[ge..ns]
        .iter()
        .all(|&id| resolved.newline_ids.contains(&id))
}

fn paint_frame_canvas(
    positions: &mut [[i64; 3]],
    group: &EmittedGroup,
    frame_end: usize,
    base: i64,
) -> i64 {
    let halo_lo = (base - 1).max(0);
    let (llm_th, llm_tw) = group.thumb_llm_grid;
    let has_slices = !group.slices.is_empty();
    let (llm_sh, llm_sw) = group.slice_llm_grid;
    let (canvas_h, canvas_w) = if has_slices {
        (group.rows * llm_sh, group.cols * llm_sw)
    } else {
        (llm_th.max(1), llm_tw.max(1))
    };

    for pos in &mut positions[group.im_start_pos..frame_end] {
        *pos = [base, base, base];
    }

    // `<image>` opening halo
    positions[group.im_start_pos][1] = halo_lo;
    positions[group.im_start_pos][2] = halo_lo;

    // `</image>` closing halo
    let im_end_pos = group.thumb_range.end;
    if im_end_pos < frame_end {
        positions[im_end_pos][1] = base + canvas_h as i64;
        positions[im_end_pos][2] = base + canvas_w as i64;
    }

    // Thumbnail visual tokens
    debug_assert_eq!(llm_th * llm_tw, group.thumb_range.len());
    let h_c = if has_slices && canvas_h > 0 && canvas_w > 0 {
        linspace_round(canvas_h, llm_th)
    } else {
        (0..llm_th as i64).collect()
    };
    let w_c = if has_slices && canvas_h > 0 && canvas_w > 0 {
        linspace_round(canvas_w, llm_tw)
    } else {
        (0..llm_tw as i64).collect()
    };
    let mut cur = group.thumb_range.start;
    for &hv in &h_c {
        for &wv in &w_c {
            positions[cur] = [base, base + hv, base + wv];
            cur += 1;
        }
    }

    // Slice visual tokens and `<slice>` / `</slice>` corner positions
    for (k, s_range) in group.slices.iter().enumerate() {
        let gr = k / group.cols;
        let gc = k % group.cols;
        let h_off = (gr * llm_sh) as i64;
        let w_off = (gc * llm_sw) as i64;

        let slice_start_pos = s_range.start - 1;
        if slice_start_pos >= group.im_start_pos {
            positions[slice_start_pos][1] = base + h_off;
            positions[slice_start_pos][2] = base + w_off;
        }
        let slice_end_pos = s_range.end;
        debug_assert!(llm_sh > 0 && llm_sw > 0);
        let (end_h, end_w) = (h_off + llm_sh as i64 - 1, w_off + llm_sw as i64 - 1);
        if slice_end_pos < frame_end {
            positions[slice_end_pos][1] = base + end_h;
            positions[slice_end_pos][2] = base + end_w;
        }

        debug_assert_eq!(llm_sh * llm_sw, s_range.len());
        let mut cur = s_range.start;
        for hr in 0..llm_sh as i64 {
            for wc in 0..llm_sw as i64 {
                positions[cur] = [base, base + h_off + hr, base + w_off + wc];
                cur += 1;
            }
        }
    }

    // Newline tokens between slice rows sit one column outside the right edge of the ended row.
    if has_slices {
        for k in 0..group.slices.len().saturating_sub(1) {
            let gap_s = group.slices[k].end;
            let gap_e = group.slices[k + 1].start;
            if gap_e.saturating_sub(gap_s) <= 2 {
                continue;
            }
            let row_ended = k / group.cols;
            let boundary_h = ((row_ended + 1) * llm_sh) as i64 - 1;
            let right_edge_w = (group.cols * llm_sw) as i64;
            for nl_pos in (gap_s + 1)..(gap_e - 1) {
                positions[nl_pos][1] = base + boundary_h;
                positions[nl_pos][2] = base + right_edge_w;
            }
        }
    }

    base + (canvas_h.max(canvas_w) as i64) + 1
}

fn compute_canvas_positions(
    tokens: &[u32],
    groups: &[EmittedGroup],
    resolved: &ResolvedTokens,
) -> Vec<[i64; 3]> {
    let seq_len = tokens.len();
    if groups.is_empty() {
        return (0..seq_len).map(|p| [p as i64; 3]).collect();
    }
    let mut positions = vec![[0i64; 3]; seq_len];
    let mut pos = 0i64;
    let mut cursor = 0usize;

    let mut idx = 0usize;
    while idx < groups.len() {
        let mut end_idx = idx + 1;
        while end_idx < groups.len()
            && is_tight_gap(tokens, &groups[end_idx - 1], &groups[end_idx], resolved)
        {
            end_idx += 1;
        }

        if end_idx - idx == 1 {
            let g = &groups[idx];
            let group_start = g.im_start_pos;
            let group_end = group_end_pos(tokens, g, resolved);
            for p in cursor..group_start {
                positions[p] = [pos, pos, pos];
                pos += 1;
            }
            pos = paint_frame_canvas(&mut positions, g, group_end, pos);
            cursor = group_end;
        } else {
            let frames = &groups[idx..end_idx];
            let group_start = frames[0].im_start_pos;
            let group_end = group_end_pos(tokens, frames.last().unwrap(), resolved);
            for p in cursor..group_start {
                positions[p] = [pos, pos, pos];
                pos += 1;
            }
            let mut frame_cursor = group_start;
            for (frame_idx, vf) in frames.iter().enumerate() {
                if vf.im_start_pos > frame_cursor {
                    for p in frame_cursor..vf.im_start_pos {
                        positions[p] = [pos, pos, pos];
                        pos += 1;
                    }
                }
                if frame_idx > 0 {
                    // Buffer so this frame's opening `<image>` `halo_lo = pos - 1` does not
                    // collide on H/W with the preceding gap token or adjacent closing delimiter.
                    pos += 1;
                }
                let frame_end = group_end_pos(tokens, vf, resolved).min(group_end);
                pos = paint_frame_canvas(&mut positions, vf, frame_end, pos);
                frame_cursor = frame_end;
            }
            for p in frame_cursor..group_end {
                positions[p] = [pos, pos, pos];
                pos += 1;
            }
            cursor = group_end;
        }
        idx = end_idx;
    }

    for p in cursor..seq_len {
        positions[p] = [pos, pos, pos];
        pos += 1;
    }
    positions
}

pub(crate) fn prepare_input(
    frontend: &Frontend,
    processor: Option<&ImageProcessor>,
    rendered: &RenderedPrompt,
    images: &[ImageDescription],
    image_tokens: Option<&ImageTokenLayout>,
    position_dimensions: usize,
) -> Result<PreparedInput> {
    let Some(processor) = processor else {
        if !images.is_empty() {
            return Err("image processing is unavailable".into());
        }
        let len = rendered.token_ids.len();
        return Ok(PreparedInput {
            tokens: rendered.token_ids.clone(),
            token_expansions: vec![],
            data: PromptData {
                positions: if position_dimensions == 3 {
                    (0..len).map(|p| [p as i64; 3]).collect()
                } else {
                    vec![]
                },
                vision_token_indices: vec![-1; len],
                ..Default::default()
            },
            conditioning: vec![],
            conditioned_inputs: vec![],
        });
    };

    let sc = processor
        .sliced_canvas()
        .ok_or("sliced-canvas image layout requires sliced-canvas image settings")?;
    let resolved = match sc.resolved_tokens() {
        Some(cached) => std::borrow::Cow::Borrowed(cached),
        None => std::borrow::Cow::Owned(resolve_tokens(frontend, processor, image_tokens)?),
    };
    let merge = sc.settings().spatial_merge_size;
    let video_cfg = processor.video_config();
    let has_video_inputs = images.iter().any(ImageDescription::is_video);

    // Locate all placeholder occurrences left-to-right.
    let mut matches: Vec<(usize, usize, PlaceholderKind)> = Vec::new();
    let mut scan = 0usize;
    while scan < rendered.token_ids.len() {
        if let Some((len, kind)) = match_placeholder(&rendered.token_ids, scan, &resolved) {
            matches.push((scan, len, kind));
            scan += len;
        } else {
            let tok = rendered.token_ids[scan];
            if tok == resolved.image_id
                || resolved.video_id == Some(tok)
                || tok == resolved.start_id
                || tok == resolved.end_id
                || tok == resolved.slice_start_id
                || tok == resolved.slice_end_id
            {
                return Err("prompt contains unexpanded image or slice delimiter tokens".into());
            }
            scan += 1;
        }
    }
    let has_video_placeholders = matches.iter().any(|(_, _, k)| *k == PlaceholderKind::Video);
    if (has_video_inputs || has_video_placeholders) && (video_cfg.is_none() || resolved.video_id.is_none()) {
        return Err(
            "sliced-canvas video inputs require prepared frontend video settings and video_feature_token"
                .into(),
        );
    }
    if matches.len() != images.len() {
        return Err("image placeholder count does not match input images".into());
    }

    if images.is_empty() {
        let len = rendered.token_ids.len();
        return Ok(PreparedInput {
            tokens: rendered.token_ids.clone(),
            token_expansions: vec![],
            data: PromptData {
                positions: if position_dimensions == 3 {
                    (0..len).map(|p| [p as i64; 3]).collect()
                } else {
                    vec![]
                },
                vision_token_indices: vec![-1; len],
                ..Default::default()
            },
            conditioning: vec![],
            conditioned_inputs: vec![],
        });
    }

    let _ = processor.describe_inputs(images)?;
    let mut plans: Vec<(SlicedCanvasPlan, usize)> = Vec::with_capacity(images.len());
    for ((_, _, kind), img) in matches.iter().zip(images) {
        match (*kind, img.is_video()) {
            (PlaceholderKind::Image, false) => {
                plans.push((sc.plan(img.width(), img.height())?, 1));
            }
            (PlaceholderKind::Video, true) => {
                let cfg = video_cfg.ok_or("prepared model does not declare video settings")?;
                let chunks = usize::try_from(img.geometry.grid_thw[0])
                    .ok()
                    .filter(|&c| c >= 1)
                    .ok_or("invalid sliced-canvas video temporal chunk count")?;
                let plan =
                    sc.video_frame_plan(img.width(), img.height(), cfg.min_pixels, cfg.max_pixels)?;
                if plan.tokens.checked_mul(chunks) != Some(img.geometry.tokens) {
                    return Err("sliced-canvas video token count does not match frame plan".into());
                }
                plans.push((plan, chunks));
            }
            (PlaceholderKind::Image, true) => {
                return Err("sliced-canvas image placeholder matched a video input".into());
            }
            (PlaceholderKind::Video, false) => {
                return Err("sliced-canvas video placeholder matched a still image input".into());
            }
        }
    }

    let use_timestamps =
        video_cfg.is_some_and(|cfg| cfg.framing == VideoFramingKind::TimestampedBracketed);

    let mut tokens: Vec<u32> = Vec::new();
    let mut indices: Vec<i32> = Vec::new();
    let mut conditioning: Vec<ConditioningEvent> = Vec::with_capacity(images.len());
    let mut token_expansions: Vec<(usize, usize)> = Vec::with_capacity(images.len());
    let mut groups: Vec<EmittedGroup> = Vec::with_capacity(images.len());
    let mut feature = 0i32;

    let emit_frame = |tokens: &mut Vec<u32>,
                      indices: &mut Vec<i32>,
                      groups: &mut Vec<EmittedGroup>,
                      feature: &mut i32,
                      plan: &SlicedCanvasPlan,
                      visual_token_id: u32| {
        let im_start_pos = tokens.len();
        tokens.push(resolved.start_id);
        indices.push(-1);

        let thumb_tokens = plan.thumb_tokens();
        let t_bs = tokens.len();
        tokens.extend(std::iter::repeat_n(visual_token_id, thumb_tokens));
        indices.extend(*feature..*feature + thumb_tokens as i32);
        *feature += thumb_tokens as i32;
        let t_be = tokens.len();

        tokens.push(resolved.end_id);
        indices.push(-1);

        let mut slice_ranges = Vec::with_capacity(plan.num_slices());
        if plan.num_slices() > 0 {
            let slice_tokens = plan.slice_tokens();
            for r in 0..plan.rows {
                if r > 0 {
                    tokens.extend_from_slice(&resolved.newline_ids);
                    indices.extend(std::iter::repeat_n(-1, resolved.newline_ids.len()));
                }
                for _ in 0..plan.cols {
                    tokens.push(resolved.slice_start_id);
                    indices.push(-1);
                    let s_bs = tokens.len();
                    tokens.extend(std::iter::repeat_n(visual_token_id, slice_tokens));
                    indices.extend(*feature..*feature + slice_tokens as i32);
                    *feature += slice_tokens as i32;
                    let s_be = tokens.len();
                    tokens.push(resolved.slice_end_id);
                    indices.push(-1);
                    slice_ranges.push(s_bs..s_be);
                }
            }
        }
        groups.push(EmittedGroup {
            im_start_pos,
            thumb_range: t_bs..t_be,
            thumb_llm_grid: (plan.thumb_grid.0 / merge, plan.thumb_grid.1 / merge),
            slices: slice_ranges,
            rows: plan.rows,
            cols: plan.cols,
            slice_llm_grid: (plan.slice_grid.0 / merge, plan.slice_grid.1 / merge),
        });
    };

    let mut cursor = 0usize;
    for (img_idx, (&(match_start, match_len, kind), &(ref plan, chunks))) in
        matches.iter().zip(&plans).enumerate()
    {
        if match_start > cursor {
            let slice = &rendered.token_ids[cursor..match_start];
            tokens.extend_from_slice(slice);
            indices.extend(std::iter::repeat_n(-1, slice.len()));
        }

        let span_start = tokens.len();
        if let Some((id_start, id_end)) = resolved.image_id_bounds {
            tokens.push(id_start);
            indices.push(-1);
            let idx_tokens = frontend.encode(&img_idx.to_string(), false)?;
            indices.extend(std::iter::repeat_n(-1, idx_tokens.len()));
            tokens.extend_from_slice(&idx_tokens);
            tokens.push(id_end);
            indices.push(-1);
        }

        match kind {
            PlaceholderKind::Image => {
                emit_frame(
                    &mut tokens,
                    &mut indices,
                    &mut groups,
                    &mut feature,
                    plan,
                    resolved.image_id,
                );
                conditioning.push(ConditioningEvent {
                    position: span_start as u64,
                    identity: images[img_idx].identity,
                });
            }
            PlaceholderKind::Video => {
                let vid_tok = resolved
                    .video_id
                    .ok_or("sliced-canvas video expansion requires video_feature_token")?;
                let desc = &images[img_idx];
                if use_timestamps && desc.video_chunk_timestamps_ms.len() != chunks {
                    return Err("video timestamp count does not match temporal chunk count".into());
                }
                for chunk_idx in 0..chunks {
                    let cond_pos = if chunk_idx == 0 {
                        span_start
                    } else {
                        tokens.len()
                    };
                    let identity = desc
                        .video_chunk_identities
                        .get(chunk_idx)
                        .copied()
                        .unwrap_or(desc.identity);
                    conditioning.push(ConditioningEvent {
                        position: cond_pos as u64,
                        identity,
                    });
                    emit_frame(
                        &mut tokens,
                        &mut indices,
                        &mut groups,
                        &mut feature,
                        plan,
                        vid_tok,
                    );
                    if use_timestamps {
                        let seconds = desc.video_chunk_timestamps_ms[chunk_idx] as f64 / 1000.0;
                        let label_ids = frontend.encode(&format!("{seconds:.1} seconds"), false)?;
                        if label_ids.iter().any(|&id| {
                            is_structural_token(id, &resolved)
                                || id == resolved.image_id
                                || Some(id) == resolved.video_id
                        }) {
                            return Err(
                                "sliced-canvas video timestamp label must encode as ordinary text tokens"
                                    .into(),
                            );
                        }
                        tokens.extend_from_slice(&label_ids);
                        indices.extend(std::iter::repeat_n(-1, label_ids.len()));
                    }
                }
            }
        }

        let span_end = tokens.len();
        let emitted = span_end - span_start;
        if emitted < match_len {
            return Err("sliced-canvas expanded span is shorter than its placeholder".into());
        }
        token_expansions.push((match_start + match_len - 1, emitted - match_len));
        cursor = match_start + match_len;
    }

    if cursor < rendered.token_ids.len() {
        let tail = &rendered.token_ids[cursor..];
        tokens.extend_from_slice(tail);
        indices.extend(std::iter::repeat_n(-1, tail.len()));
    }

    let positions = if position_dimensions == 3 {
        compute_canvas_positions(&tokens, &groups, &resolved)
    } else {
        vec![]
    };

    Ok(PreparedInput {
        tokens,
        token_expansions,
        data: PromptData {
            positions,
            vision_token_indices: indices,
            spans: vec![],
            ..Default::default()
        },
        conditioning,
        conditioned_inputs: vec![],
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frontend::{
        Asset, FrontendAssets,
        images::{ImageLimits, ImageSettings, RgbImage, SlicedCanvasImageSettings},
    };
    use sha2::{Digest, Sha256};

    fn test_frontend() -> Frontend {
        static SERIAL: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let root = std::env::temp_dir().join(format!(
            "flare-sliced-canvas-layout-{}-{}",
            std::process::id(),
            SERIAL.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&root).unwrap();
        let vocab: tokenizers::models::bpe::Vocab = (0..128)
            .map(|id| ((id as u8 as char).to_string(), id))
            .collect();
        let model = tokenizers::models::bpe::BPE::builder()
            .vocab_and_merges(vocab, vec![])
            .build()
            .unwrap();
        let mut tokenizer = tokenizers::Tokenizer::new(model);
        tokenizer
            .add_special_tokens(
                [
                    "<unk>",
                    "<image>",
                    "</image>",
                    "<slice>",
                    "</slice>",
                    "<image_id>",
                    "</image_id>",
                ]
                .map(|t| tokenizers::AddedToken::from(t, true)),
            )
            .unwrap();
        let asset = |name: &str, bytes: &[u8]| {
            let path = root.join(name);
            std::fs::write(&path, bytes).unwrap();
            Asset {
                range: None,
                path,
                sha256: format!("{:x}", Sha256::digest(bytes)),
            }
        };
        let frontend = Frontend::load(
            FrontendAssets {
                tokenizer: asset(
                    "tokenizer.json",
                    tokenizer.to_string(false).unwrap().as_bytes(),
                ),
                tokens: Default::default(),
                chat_template: Some(asset(
                    "chat_template.jinja",
                    br#"{%- for m in messages -%}{%- mark -%}{%- if m.content is string -%}{{ m.content }}{%- else -%}{%- for p in m.content -%}{%- if p.type == 'image' -%}(<image>./</image>){%- else -%}{{ p.text }}{%- endif -%}{%- if not loop.last -%}{{ '\n' }}{%- endif -%}{%- endfor -%}{%- endif -%}{%- endfor -%}"#,
                )),
            },
            serde_json::Map::new(),
        )
        .unwrap();
        std::fs::remove_dir_all(root).unwrap();
        frontend
    }

    fn make_processor(use_image_id: bool) -> ImageProcessor {
        ImageProcessor::load(
            ImageSettings::SlicedCanvas(SlicedCanvasImageSettings {
                patch_size: 14,
                spatial_merge_size: 4,
                scale_resolution: 448,
                max_slice_nums: 9,
                position_grid_size: 70,
                image_mean: [0.5, 0.5, 0.5],
                image_std: [0.5, 0.5, 0.5],
                placeholder_text: "<image>./</image>".into(),
                image_token: "<unk>".into(),
                image_start_token: "<image>".into(),
                image_end_token: "</image>".into(),
                slice_start_token: "<slice>".into(),
                slice_end_token: "</slice>".into(),
                image_id_start_token: if use_image_id { "<image_id>".into() } else { String::new() },
                image_id_end_token: if use_image_id { "</image_id>".into() } else { String::new() },
            }),
            ImageLimits {
                max_patches_per_image: 16_384,
                max_total_patches: 32_768,
                patches_per_feature: 16,
                ..ImageLimits::default()
            },
        )
        .unwrap()
    }

    #[test]
    fn expands_parenthesized_sentinel_slices_and_canvas_mrope_positions() {
        let frontend = test_frontend();
        let proc = make_processor(true);
        let unk_id = frontend.encode("<unk>", false).unwrap()[0];
        let im_start_id = frontend.encode("<image>", false).unwrap()[0];
        let im_end_id = frontend.encode("</image>", false).unwrap()[0];
        let slice_start_id = frontend.encode("<slice>", false).unwrap()[0];

        let rendered = frontend
            .render_chat(
                &[serde_json::json!({
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Hi"},
                        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}},
                        {"type": "text", "text": "?"}
                    ]
                })],
                serde_json::json!({"add_generation_prompt": true})
                    .as_object()
                    .unwrap(),
            )
            .unwrap();

        // 1344x896 -> thumbnail + 3x2 = 6 slices.
        let img = RgbImage::new(1344, 896, vec![90; 1344 * 896 * 3]).unwrap();
        let desc = proc.describe_image(&img).unwrap();
        let layout = ImageTokenLayout {
            feature_token: unk_id,
            span: None,
            video_feature_token: None,
        };
        let prepared = prepare_input(
            &frontend,
            Some(&proc),
            &rendered,
            std::slice::from_ref(&desc),
            Some(&layout),
            3,
        )
        .unwrap();

        assert_eq!(
            prepared.tokens.iter().filter(|&&id| id == unk_id).count(),
            desc.geometry.tokens
        );
        assert_eq!(
            prepared.tokens.iter().filter(|&&id| id == slice_start_id).count(),
            6
        );
        assert_eq!(prepared.data.positions.len(), prepared.tokens.len());

        // Find `<image>` and `</image>` and check halo positions.
        let im_pos = prepared.tokens.iter().position(|&id| id == im_start_id).unwrap();
        let base = prepared.data.positions[im_pos][0];
        assert_eq!(prepared.data.positions[im_pos], [base, (base - 1).max(0), (base - 1).max(0)]);
        let im_end = prepared.tokens.iter().position(|&id| id == im_end_id).unwrap();
        assert!(prepared.data.positions[im_end][1] > base);
        assert!(prepared.data.positions[im_end][2] > base);
        // Trailing `?` advances monotonically in 1D after canvas max(H, W) + 1.
        let last = *prepared.data.positions.last().unwrap();
        assert_eq!(last[0], last[1]);
        assert_eq!(last[1], last[2]);
        assert!(last[0] > base);
    }

    #[test]
    fn keeps_user_spelled_placeholder_ordinary_and_buffers_tight_gap_video_frames() {
        let frontend = test_frontend();
        let proc = make_processor(false);
        let unk_id = frontend.encode("<unk>", false).unwrap()[0];
        let im_start_id = frontend.encode("<image>", false).unwrap()[0];
        let layout = ImageTokenLayout {
            feature_token: unk_id,
            span: None,
            video_feature_token: None,
        };

        // User-spelled literal `(<image>./</image>)` in an ordinary string message must not be
        // treated as a template image placeholder when zero images are attached.
        let ordinary_rendered = frontend
            .render_chat(
                &[serde_json::json!({
                    "role": "user",
                    "content": "Explain (<image>./</image>) syntax."
                })],
                serde_json::json!({"add_generation_prompt": true})
                    .as_object()
                    .unwrap(),
            )
            .unwrap();
        let ordinary_prepared = prepare_input(
            &frontend,
            Some(&proc),
            &ordinary_rendered,
            &[],
            Some(&layout),
            3,
        )
        .unwrap();
        assert_eq!(ordinary_prepared.tokens, ordinary_rendered.token_ids);
        assert_eq!(ordinary_prepared.data.positions.len(), ordinary_prepared.tokens.len());

        // Two consecutive unsliced frames separated only by `\n` form a tight-gap video group
        // whose second frame base includes the +1 halo buffer.
        let video_rendered = frontend
            .render_chat(
                &[serde_json::json!({
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}},
                        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}},
                        {"type": "text", "text": "Go"}
                    ]
                })],
                serde_json::json!({"add_generation_prompt": true})
                    .as_object()
                    .unwrap(),
            )
            .unwrap();
        let frame = RgbImage::new(448, 448, vec![64; 448 * 448 * 3]).unwrap();
        let desc = proc.describe_image(&frame).unwrap();
        let video_prepared = prepare_input(
            &frontend,
            Some(&proc),
            &video_rendered,
            &[desc.clone(), desc.clone()],
            Some(&layout),
            3,
        )
        .unwrap();
        let im_starts: Vec<usize> = video_prepared
            .tokens
            .iter()
            .enumerate()
            .filter_map(|(i, &t)| (t == im_start_id).then_some(i))
            .collect();
        assert_eq!(im_starts.len(), 2);
        // First frame at position 0 (8x8 LLM grid): base_0 = 0, ends at pos = 0 + 8 + 1 = 9;
        // `\n` sits at pos = 9; +1 halo buffer -> second frame base_1 = 11, halo_lo_1 = 10 > 9.
        let gap_pos = video_prepared.data.positions[im_starts[1] - 1];
        let second_open = video_prepared.data.positions[im_starts[1]];
        assert_eq!(gap_pos, [9, 9, 9]);
        assert_eq!(second_open, [11, 10, 10]);

        // Zero-gap adjacent frames (`(<image>./</image>)(<image>./</image>)` with no separator)
        // keep distinct group boundaries and non-colliding H/W halo coordinates.
        let zero_gap_rendered = RenderedPrompt {
            token_ids: frontend
                .encode("(<image>./</image>)(<image>./</image>)Go", false)
                .unwrap(),
            ..ordinary_rendered
        };
        let zero_gap = prepare_input(
            &frontend,
            Some(&proc),
            &zero_gap_rendered,
            &[desc.clone(), desc.clone()],
            Some(&layout),
            3,
        )
        .unwrap();
        let zg_starts: Vec<usize> = zero_gap
            .tokens
            .iter()
            .enumerate()
            .filter_map(|(i, &t)| (t == im_start_id).then_some(i))
            .collect();
        assert_eq!(zg_starts.len(), 2);
        let first_close = zero_gap.data.positions[zg_starts[1] - 1];
        let second_zg_open = zero_gap.data.positions[zg_starts[1]];
        assert_eq!(first_close, [0, 8, 8]);
        assert_eq!(second_zg_open, [10, 9, 9]);

        // Declared `frontend.image_tokens.span` and mismatched `ImageDescription` geometry fail closed.
        let span_layout = ImageTokenLayout {
            feature_token: unk_id,
            span: Some(crate::model::contract::ImageSpan {
                start_token: im_start_id,
                end_token: frontend.encode("</image>", false).unwrap()[0],
                max_tokens: 128,
                interior_tokens: vec![],
                unscoped_tokens: vec![],
            }),
            video_feature_token: None,
        };
        assert!(resolve_tokens(&frontend, &proc, Some(&span_layout)).is_err());

        let mut forged = desc;
        forged.geometry.patches += 16;
        assert!(
            prepare_input(
                &frontend,
                Some(&proc),
                &video_rendered,
                &[forged.clone(), forged],
                Some(&layout),
                3,
            )
            .is_err()
        );
    }

    #[test]
    fn non_special_added_delimiter_tokens_stay_neutralized_in_user_prose() {
        static SERIAL: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let root = std::env::temp_dir().join(format!(
            "flare-sliced-canvas-nonspecial-{}-{}",
            std::process::id(),
            SERIAL.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&root).unwrap();
        let vocab: tokenizers::models::bpe::Vocab = (0..128)
            .map(|id| ((id as u8 as char).to_string(), id))
            .collect();
        let model = tokenizers::models::bpe::BPE::builder()
            .vocab_and_merges(vocab, vec![])
            .build()
            .unwrap();
        let mut tokenizer = tokenizers::Tokenizer::new(model);
        tokenizer
            .add_special_tokens([tokenizers::AddedToken::from("<unk>", true)])
            .unwrap();
        // Register `<image>`, `</image>`, `<slice>`, `</slice>`, `<image_id>`, and `</image_id>`
        // via `add_tokens` with `special: false` (`AddedToken::from(..., false)`).
        tokenizer
            .add_tokens(
                [
                    "<image>",
                    "</image>",
                    "<slice>",
                    "</slice>",
                    "<image_id>",
                    "</image_id>",
                ]
                .map(|t| tokenizers::AddedToken::from(t, false)),
            )
            .unwrap();
        assert!(
            !tokenizer
                .get_added_vocabulary()
                .is_special_token("<slice>")
        );
        let asset = |name: &str, bytes: &[u8]| {
            let path = root.join(name);
            std::fs::write(&path, bytes).unwrap();
            Asset {
                range: None,
                path,
                sha256: format!("{:x}", Sha256::digest(bytes)),
            }
        };
        let tok_bytes = tokenizer.to_string(false).unwrap().into_bytes();
        let tpl_bytes = br#"{%- for m in messages -%}{%- mark -%}{%- if m.content is string -%}{{ m.content }}{%- else -%}{%- for p in m.content -%}{%- if p.type == 'image' -%}(<image>./</image>){%- else -%}{{ p.text }}{%- endif -%}{%- if not loop.last -%}{{ '\n' }}{%- endif -%}{%- endfor -%}{%- endif -%}{%- endfor -%}"#;
        let sc_settings = ImageSettings::SlicedCanvas(SlicedCanvasImageSettings {
            patch_size: 14,
            spatial_merge_size: 4,
            scale_resolution: 448,
            max_slice_nums: 9,
            position_grid_size: 70,
            image_mean: [0.5, 0.5, 0.5],
            image_std: [0.5, 0.5, 0.5],
            placeholder_text: "<image>./</image>".into(),
            image_token: "<unk>".into(),
            image_start_token: "<image>".into(),
            image_end_token: "</image>".into(),
            slice_start_token: "<slice>".into(),
            slice_end_token: "</slice>".into(),
            image_id_start_token: "<image_id>".into(),
            image_id_end_token: "</image_id>".into(),
        });

        // Without `ImageSettings` registration, `special: false` `<slice>` in user prose
        // tokenizes as the added delimiter token ID and is rejected by `prepare_input`.
        let bare_frontend = Frontend::load(
            FrontendAssets {
                tokenizer: asset("bare_tok.json", &tok_bytes),
                tokens: Default::default(),
                chat_template: Some(asset("bare_tpl.jinja", tpl_bytes)),
            },
            serde_json::Map::new(),
        )
        .unwrap();
        let msg = [serde_json::json!({
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}},
                {"type": "text", "text": "Literal <slice> and </slice> and <image_id>0</image_id> in prose"}
            ]
        })];
        let proc = make_processor(true);
        let desc = proc
            .describe_image(&RgbImage::new(448, 448, vec![64u8; 448 * 448 * 3]).unwrap())
            .unwrap();
        let bare_rendered = bare_frontend
            .render_chat(&msg, &serde_json::Map::new())
            .unwrap();
        let Err(bare_err) = prepare_input(
            &bare_frontend,
            Some(&proc),
            &bare_rendered,
            std::slice::from_ref(&desc),
            None,
            3,
        ) else {
            panic!("expected unexpanded delimiter rejection without ImageSettings controls");
        };
        let bare_err = bare_err.to_string();
        assert!(bare_err.contains("unexpanded image or slice delimiter"), "{bare_err}");

        // Loading through `Frontend::load_with_settings` registers all `SlicedCanvas` delimiter
        // tokens in `Frontend.controls`, neutralizing user-spelled `<slice>`/`</slice>`/`<image_id>`
        // into ordinary BPE pieces while still expanding the template's image placeholder cleanly.
        let frontend_settings = crate::frontend::FrontendSettings {
            prompt_encoder: crate::frontend::PromptEncoder::Jinja,
            image_placeholder_token_id: None,
            tokenizer: crate::frontend::TokenizerSettings::default(),
            eos_token_ids: Vec::new(),
            template_encoding: crate::frontend::TemplateEncoding::default(),
            image: Some(sc_settings),
            video: None,
        };
        let configured_frontend = Frontend::load_with_settings(
            FrontendAssets {
                tokenizer: asset("cfg_tok.json", &tok_bytes),
                tokens: Default::default(),
                chat_template: Some(asset("cfg_tpl.jinja", tpl_bytes)),
            },
            serde_json::Map::new(),
            &frontend_settings,
        )
        .unwrap();
        let _ = std::fs::remove_dir_all(&root);

        let slice_start_id = configured_frontend.encode("<slice>", false).unwrap()[0];
        let slice_end_id = configured_frontend.encode("</slice>", false).unwrap()[0];
        let rendered = configured_frontend
            .render_chat(&msg, &serde_json::Map::new())
            .unwrap();
        assert!(!rendered.token_ids.contains(&slice_start_id));
        assert!(!rendered.token_ids.contains(&slice_end_id));

        let prepared = prepare_input(
            &configured_frontend,
            Some(&proc),
            &rendered,
            &[desc],
            None,
            3,
        )
        .unwrap();
        assert_eq!(prepared.data.positions.len(), prepared.tokens.len());
    }
}
