// SPDX-License-Identifier: Apache-2.0
//! Media panels shared by the serving terminal and Orbit.

use super::*;
use crate::scheduler::DiffusionOutputKind;
use crate::server::media::{MediaLayout, MediaSnapshot, Observation, Output};

#[derive(Default)]
pub(super) struct MediaView {
    sample: MediaSnapshot,
    finishes: VecDeque<(Instant, u64)>,
    pace: VecDeque<(Instant, f64)>,
}

impl History {
    /// Pair the model sample with optional media telemetry from the same poll.
    pub fn sample_media(&mut self, now: Instant, sample: Option<MediaSnapshot>) {
        let Some(sample) = sample else {
            self.media = None;
            return;
        };
        let view = self.media.get_or_insert_with(MediaView::default);
        if view.sample.layout != sample.layout
            || ready(&sample) < ready(&view.sample)
            || view
                .finishes
                .back()
                .is_some_and(|(at, _)| now.duration_since(*at).as_secs() >= 60)
        {
            *view = MediaView::default();
        }
        view.finishes.push_back((now, ready(&sample)));
        while view.finishes.len() > 1 && now.duration_since(view.finishes[1].0).as_secs() >= 60 {
            view.finishes.pop_front();
        }
        if let Some(job) = sample.jobs.first() {
            let previous = view.sample.jobs.first().filter(|old| old.id == job.id);
            if previous.is_none() {
                view.pace.clear();
            }
            // A slow step may span many refreshes. Record the interval once.
            if let Some(value) = pace(job)
                && (matches!(job.output, Output::Speech { .. })
                    || previous.is_none_or(|old| old.steps != job.steps))
            {
                view.pace.push_back((now, value));
            }
        }
        while view
            .pace
            .front()
            .is_some_and(|(at, _)| now.duration_since(*at).as_secs_f64() > HISTORY)
        {
            view.pace.pop_front();
        }
        view.sample = sample;
    }

    /// Draw aggregate panels when the node provides media metrics.
    pub fn render_media(&self, frame: &mut Frame, area: Rect) -> bool {
        if let Some(view) = &self.media {
            view.render(frame, area, self, None);
            return true;
        }
        false
    }
}

fn ready(s: &MediaSnapshot) -> u64 {
    [
        s.images_ready,
        s.videos_ready,
        s.audio_ready,
        s.speech_ready,
        s.transcripts_ready,
    ]
    .into_iter()
    .fold(0, u64::saturating_add)
}

fn ms(ns: u64) -> String {
    if ns == 0 {
        "—".into()
    } else {
        format!("{:.1} ms", ns as f64 / 1e6)
    }
}

fn pace(job: &Observation) -> Option<f64> {
    match job.output {
        Output::Speech { .. } if job.audio_ns > 0 => Some(job.audio_ns as f64 / 1e9 / job.elapsed),
        Output::Diffusion { .. } if job.step_ns > 0 => Some(job.step_ns as f64 / 1e9),
        _ => None,
    }
}

fn description(job: &Observation) -> String {
    match job.output {
        Output::Diffusion {
            resolution: r,
            conditioned,
        } => match r.output_kind {
            DiffusionOutputKind::Image { .. } => format!(
                "{} {}×{}",
                if conditioned { "Edit" } else { "Image" },
                r.width,
                r.height
            ),
            DiffusionOutputKind::Video { has_audio, .. } => format!(
                "Video{} {}×{}",
                if has_audio { " + audio" } else { "" },
                r.width,
                r.height
            ),
            DiffusionOutputKind::Audio {
                sample_rate,
                channels,
                ..
            } => format!("Audio {sample_rate} Hz · {channels} ch"),
        },
        Output::Speech { .. } => "Speech".into(),
        Output::Transcript { seconds } => format!("Clip {seconds:.1}s"),
    }
}

fn clip_format(resolution: crate::scheduler::DiffusionResolution) -> String {
    format!(
        "{}f @ {} fps · {:.1}s",
        resolution.frames(),
        resolution.fps(),
        resolution.frames() as f64 / resolution.fps() as f64
    )
}

fn progress(job: &Observation) -> String {
    if job.total > 0 {
        format!("{:?} {}/{}", job.stage, job.steps, job.total)
    } else if job.audio_ns > 0 {
        format!("{:.1}s audio", job.audio_ns as f64 / 1e9)
    } else {
        format!("{:?}", job.stage)
    }
}

fn panel(frame: &mut Frame, area: Rect, title: &str, rows: Vec<String>, color: Color) {
    let block = Block::bordered()
        .border_type(BorderType::Rounded)
        .border_style(Style::default().fg(MUTED))
        .title(format!(" {title} "))
        .title_style(Style::default().fg(TEXT).add_modifier(Modifier::BOLD));
    let lines: Vec<_> = rows
        .into_iter()
        .enumerate()
        .map(|(i, row)| {
            Line::from(format!(" {row}")).style(Style::default().fg(if i == 0 {
                color
            } else {
                TEXT
            }))
        })
        .collect();
    frame.render_widget(Paragraph::new(lines).block(block), area);
}

impl MediaView {
    pub(super) fn busy(&self) -> bool {
        self.sample.running > 0 || self.sample.finalizing > 0
    }

    fn inputs(&self) -> Vec<String> {
        let s = &self.sample;
        let mut rows = Vec::new();
        if !s.audio_input && !s.image_input && !s.video_input {
            rows.push("Text prompt".into());
        }
        if s.image_input {
            rows.push(format!(
                "Images {} · {} prepared",
                s.images_in, s.prepared_images
            ));
        }
        if s.video_input {
            rows.push(format!("{} clips · {} frames", s.clips_in, s.frames_in));
        }
        if s.audio_input {
            rows.push(format!("Audio {:.1}s", s.audio_in_ns as f64 / 1e9,));
            rows.push(format!("Audio encode GPU {}", ms(s.audio_encode_gpu_ns)));
        }
        if s.image_input || s.video_input {
            rows.push(format!("Last vision GPU {}", ms(s.vision_gpu_ns)));
            rows.push(format!("Input cache {} hits", s.payload_hits));
        }
        rows
    }

    fn results(&self) -> Vec<String> {
        let s = &self.sample;
        let recent = ready(s).saturating_sub(self.finishes.front().map_or(0, |p| p.1));
        let mut rows = vec![format!("Ready {recent} / 60s · {} total", ready(s))];
        if let Some((job, at)) = s.last {
            rows.push(format!("{} · {:.1}s", description(&job), job.elapsed));
            match job.output {
                Output::Transcript { seconds } => {
                    rows.push(format!("{:.2}× real time", seconds / job.elapsed));
                    rows.push(format!("First text {}", ms(job.first_ns)));
                }
                Output::Speech { .. } => {
                    rows.push(format!(
                        "{:.2}s audio · {:.2}× playback",
                        job.audio_ns as f64 / 1e9,
                        job.audio_ns as f64 / 1e9 / job.elapsed
                    ));
                    rows.push(format!("First audio {}", ms(job.first_ns)));
                }
                Output::Diffusion { resolution, .. } if resolution.is_video() => {
                    rows.push(clip_format(resolution));
                }
                _ if job.audio_ns > 0 => {
                    rows.push(format!("{:.2}s audio", job.audio_ns as f64 / 1e9))
                }
                _ => {}
            }
            rows.push(format!("Finished {:.0}s ago", at.elapsed().as_secs_f64()));
        } else {
            if s.image_output {
                rows.push(format!("Images {}", s.images_ready));
            }
            if s.video_output {
                rows.push(format!("Videos {}", s.videos_ready));
            }
            if s.audio_output {
                rows.push(format!(
                    "Audio {} · Speech {}",
                    s.audio_ready, s.speech_ready
                ));
            }
            if s.layout == MediaLayout::Transcription {
                rows.push(format!("Transcripts {}", s.transcripts_ready));
            }
        }
        rows
    }

    fn queue(&self) -> Vec<String> {
        let s = &self.sample;
        let mut rows = vec![
            format!("{} running · {} queued", s.running, s.queued),
            format!("{} finalizing", s.finalizing),
        ];
        if s.queued > 0 {
            rows.push(format!("Oldest wait {:.1}s", s.oldest_wait_seconds));
        }
        if s.denoise_steps > 0 {
            rows.push(format!("{} denoise steps", s.denoise_steps));
        }
        rows
    }

    fn jobs(&self, width: u16, height: u16) -> Vec<String> {
        let s = &self.sample;
        let Some(job) = s.jobs.first() else {
            return if self.busy() || s.queued != 0 {
                self.queue()
            } else if s.layout == MediaLayout::Omni {
                self.results()
            } else {
                vec!["Idle".into()]
            };
        };
        if s.jobs.len() > 1 {
            let limit = height.saturating_sub(2) as usize;
            let shown = if s.jobs.len() > limit {
                limit.saturating_sub(1)
            } else {
                s.jobs.len()
            };
            let mut rows: Vec<_> = s
                .jobs
                .iter()
                .take(shown)
                .map(|j| {
                    let mut name = description(j);
                    if width < 48 {
                        name.truncate(name.find(' ').unwrap_or(name.len()));
                    }
                    let status = if j.total > 0 {
                        progress(j)
                    } else if let Some(speed) = pace(j) {
                        format!("{speed:.1}×")
                    } else {
                        String::new()
                    };
                    let mut row = format!("#{} {} {} {:.1}s", j.id, name, status, j.elapsed);
                    if width >= 48 {
                        row.push_str(&format!(" · last {:.1}s ago", j.progress_age));
                    }
                    row
                })
                .collect();
            if shown < s.jobs.len() {
                rows.push(format!("+{} more", s.jobs.len() - shown));
            }
            return rows;
        }
        let mut rows = vec![
            format!("#{} {}", job.id, description(job)),
            format!("{} · {:.1}s", progress(job), job.elapsed),
        ];
        match job.output {
            Output::Diffusion { resolution, .. } => {
                let n = width.saturating_sub(4) as usize;
                let done = n * job.steps as usize / job.total.max(1) as usize;
                rows.push(format!(
                    "{}{}",
                    "━".repeat(done),
                    "·".repeat(n.saturating_sub(done))
                ));
                let interval =
                    pace(job).map_or_else(String::new, |value| format!("{value:.2}s/step · "));
                rows.push(format!("{interval}last {:.1}s ago", job.progress_age));
                if resolution.is_video() {
                    rows.push(clip_format(resolution));
                }
            }
            Output::Speech { .. } => {
                rows.push(format!("First audio {}", ms(job.first_ns)));
                if job.audio_ns > 0 {
                    rows.push(format!("Last chunk {:.2}s ago", job.progress_age));
                    if let Some(speed) = pace(job) {
                        rows.push(format!("{speed:.2}× playback"));
                    }
                }
            }
            Output::Transcript { .. } => rows.push(format!("First text {}", ms(job.first_ns))),
        }
        rows
    }

    fn render_pace(&self, frame: &mut Frame, area: Rect, speech: bool) {
        let now = self.finishes.back().unwrap().0;
        let points = self
            .pace
            .iter()
            .map(|(at, value)| (-now.duration_since(*at).as_secs_f64(), *value))
            .collect();
        let value = self
            .sample
            .jobs
            .first()
            .and_then(pace)
            .map_or_else(|| "—".into(), |v| format!("{v:.2}"));
        let title = if speech {
            format!(" PLAYBACK  {value}× ")
        } else {
            format!(" DENOISE  {value} s/step ")
        };
        draw_plot(
            frame,
            area,
            &title,
            &[("", if speech { GREEN } else { PURPLE }, points)],
        );
    }

    pub(super) fn render(
        &self,
        frame: &mut Frame,
        area: Rect,
        history: &History,
        local: Option<(&Metrics, &worker::WorkerView)>,
    ) {
        use MediaLayout::*;
        let s = &self.sample;
        let model = history.snapshot;
        let rates = history.rates;
        let worker = local.map(|(_, w)| w).filter(|w| w.is_present());
        let chat = matches!(s.layout, Omni | VisionChat);
        let status = format!(
            " ACTIVE {}   QUEUED {}   MODEL DONE {}   FAILED {}",
            model.active, model.pending, model.completed, model.failed
        );
        let metric = |v: Option<f64>| v.map_or_else(|| "—".into(), |v| format!("{v:.2}"));
        let mut footer = vec![Line::from(status)];
        if s.layout != Diffusion && model.total_pages > 0 {
            footer.extend(kv_cache_lines(model));
        }
        if chat {
            let mut totals = format!(
                " PREFILL {}   GENERATED {}   REUSED {}",
                model.prefill_tokens, model.generated_tokens, model.reused_tokens
            );
            let verify = format!("   VERIFY {} steps/s", rate(rates.verify));
            let inline =
                s.layout == VisionChat && totals.len() + verify.len() <= area.width as usize;
            if s.speculative && inline {
                totals.push_str(&verify);
            }
            footer.push(Line::from(totals));
            if s.speculative && !inline {
                footer.push(Line::from(format!(
                    " VERIFY {} steps/s   ACCEPT {}   DEPTH {}",
                    rate(rates.verify),
                    metric(rates.acceptance),
                    metric(rates.depth)
                )));
            }
            if model.host_memory_records != 0
                || model.host_disk_records != 0
                || model.host_hits != 0
            {
                footer.push(Line::from(format!(
                    " HOST CACHE {} hits   {} reused   {} in memory / {} on disk",
                    model.host_hits,
                    model.host_reused_tokens,
                    model.host_memory_records,
                    model.host_disk_records
                )));
            }
        }
        if area.width < 64 || area.height < if local.is_some() { 22 } else { 15 } {
            let mut lines = Vec::new();
            if chat {
                lines.push(Line::from(format!(
                    " Prefill {} · Gen {} tok/s",
                    rate(rates.prefill),
                    rate(rates.generated)
                )));
            }
            if s.layout != VisionChat {
                let rows = if s.jobs.is_empty() && !self.busy() && s.queued == 0 {
                    self.results()
                } else {
                    self.jobs(area.width, 6)
                };
                lines.extend(rows.into_iter().map(|row| Line::from(format!(" {row}"))));
            }
            if s.image_input || s.video_input || s.audio_input {
                lines.extend(
                    self.inputs()
                        .into_iter()
                        .map(|row| Line::from(format!(" {row}"))),
                );
            }
            lines.extend(footer);
            if let Some(line) = worker.and_then(|w| w.compact_line()) {
                lines.push(line);
            }
            frame.render_widget(Paragraph::new(lines), area);
            return;
        }
        let [top, bottom, summary, extra] = Layout::vertical([
            Constraint::Fill(1),
            Constraint::Fill(1),
            Constraint::Length(footer.len() as u16),
            Constraint::Length(if worker.is_some() { 4 } else { 0 }),
        ])
        .areas(area);
        let split = Layout::horizontal([Constraint::Fill(1), Constraint::Fill(1)]);
        let [a, b] = split.areas(top);
        let [c, d] = split.areas(bottom);
        let output = |frame: &mut Frame, rect: Rect| {
            panel(
                frame,
                rect,
                match s.layout {
                    Transcription => "ACTIVE CLIP",
                    Speech => "SPEECH",
                    _ => match (s.image_output, s.video_output, s.audio_output) {
                        (true, false, false) => "IMAGE OUTPUT",
                        (false, true, false) => "VIDEO OUTPUT",
                        (false, false, true) => "AUDIO OUTPUT",
                        _ => "MEDIA OUTPUT",
                    },
                },
                self.jobs(rect.width, rect.height),
                PURPLE,
            )
        };
        let generate = |frame: &mut Frame, rect: Rect, label: &str| {
            plot(
                frame,
                rect,
                &format!(" {label}  {} tok/s ", rate(rates.generated)),
                history,
                &[("", GREEN, |r| r.generated)],
            )
        };
        if chat {
            let title = format!(" PREFILL  {} tok/s ", rate(rates.prefill));
            if let Some(plot) = local.and_then(|(m, _)| m.prefill_plot.get()) {
                draw_plot(
                    frame,
                    a,
                    &title,
                    &[(
                        "",
                        CYAN,
                        plot.points(crate::server::observation::monotonic_ns()),
                    )],
                );
            } else {
                plot(frame, a, &title, history, &[("", CYAN, |r| r.prefill)]);
            }
            generate(frame, b, "GENERATION");
            let has_input = s.image_input || s.video_input || s.audio_input;
            if has_input {
                panel(frame, c, "MEDIA INPUT", self.inputs(), CYAN);
            }
            if s.layout == Omni {
                output(frame, d);
            }
            if s.layout == VisionChat || !has_input {
                let spare = if has_input { d } else { c };
                if s.speculative {
                    plot(
                        frame,
                        spare,
                        &format!(
                            " ACCEPT {} / DEPTH {} ",
                            metric(rates.acceptance),
                            metric(rates.depth)
                        ),
                        history,
                        &[
                            ("accepted", GOLD, |r| r.acceptance.unwrap_or(0.0)),
                            ("depth", CYAN, |r| r.depth.unwrap_or(0.0)),
                        ],
                    );
                } else {
                    let median = s
                        .first_response_seconds
                        .map_or_else(|| "—".into(), |t| format!("{:.0} ms", t * 1000.0));
                    panel(
                        frame,
                        spare,
                        "FIRST RESPONSE",
                        vec![
                            format!("Median {median}"),
                            format!("{} requests queued", model.pending),
                        ],
                        GOLD,
                    );
                }
            }
        } else if local.is_none() {
            panel(frame, a, "MEDIA", self.queue(), PURPLE);
            panel(frame, b, "RESULTS", self.results(), GREEN);
            if s.layout == Transcription {
                generate(frame, c, "TRANSCRIPT");
            } else if s.layout == Diffusion {
                panel(
                    frame,
                    c,
                    "DENOISE",
                    vec![format!("{} completed steps", s.denoise_steps)],
                    GOLD,
                );
            } else {
                panel(
                    frame,
                    c,
                    "SPEECH",
                    vec![format!("{} streams ready", s.speech_ready)],
                    GOLD,
                );
            }
            panel(frame, d, "INPUT", self.inputs(), CYAN);
        } else {
            match s.layout {
                Transcription => {
                    panel(frame, a, "AUDIO INPUT", self.inputs(), CYAN);
                    generate(frame, b, "TRANSCRIPT");
                    output(frame, c);
                }
                Speech => {
                    self.render_pace(frame, a, true);
                    output(frame, b);
                    let mut rows = self.inputs();
                    if let Some(job) = s.jobs.first().or_else(|| s.last.as_ref().map(|v| &v.0))
                        && let Output::Speech {
                            sample_rate,
                            channels,
                            format,
                        } = job.output
                    {
                        rows.insert(0, format!("{sample_rate} Hz · {channels} ch · {format}"));
                    }
                    panel(frame, c, "AUDIO", rows, CYAN);
                }
                _ => {
                    output(frame, a);
                    self.render_pace(frame, b, false);
                    let mut queue = self.queue();
                    if s.image_input || s.audio_input || s.video_input {
                        queue.extend(self.inputs());
                    }
                    panel(frame, c, "QUEUE", queue, GOLD);
                }
            }
            panel(frame, d, "RESULTS", self.results(), GREEN);
        }
        frame.render_widget(Paragraph::new(footer), summary);
        if let Some(w) = worker {
            w.render_overview_panel(frame, extra);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scheduler::DiffusionResolution;
    use crate::server::media::Stage;

    #[test]
    fn denoise_history_samples_only_new_intervals_for_one_output() {
        let start = Instant::now();
        let mut history = History::new(start, Snapshot::default());
        let sample = |id, steps| MediaSnapshot {
            layout: MediaLayout::Diffusion,
            jobs: vec![Observation {
                id,
                output: Output::Diffusion {
                    resolution: DiffusionResolution {
                        width: 1024,
                        height: 1024,
                        patch_tokens: 1024,
                        output_kind: DiffusionOutputKind::Image { channels: 3 },
                    },
                    conditioned: false,
                },
                stage: Stage::Denoise,
                elapsed: 4.0,
                progress_age: 0.0,
                steps,
                total: 8,
                step_ns: if steps > 1 { 700_000_000 } else { 0 },
                first_ns: 0,
                audio_ns: 0,
            }],
            ..MediaSnapshot::default()
        };
        for (tick, (id, steps, intervals)) in
            [(1, 1, 0), (1, 2, 1), (1, 2, 1), (1, 3, 2), (2, 1, 0)]
                .into_iter()
                .enumerate()
        {
            history.sample_media(start + REFRESH * tick as u32, Some(sample(id, steps)));
            assert_eq!(history.media.as_ref().unwrap().pace.len(), intervals);
        }
    }
}
