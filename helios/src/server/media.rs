// SPDX-License-Identifier: Apache-2.0
//! Output progress crosses model slot release and HTTP encoding. Only scalar observations
//! survive here. The registry holds weak references to the request owners' jobs.

use super::{HttpState, diffusion_runtime::DiffusionRequest};
use crate::{
    execution::{ExecutionTiming, GraphKind},
    model::Modality,
    scheduler::{DiffusionOutputKind, DiffusionResolution},
};
use serde::{Deserialize, Serialize};
use std::{
    sync::{
        Arc, Mutex, Weak,
        atomic::{
            AtomicBool, AtomicU64,
            Ordering::{Acquire, Relaxed, Release},
        },
    },
    time::Instant,
};

#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum MediaLayout {
    #[default]
    VisionChat,
    Omni,
    Diffusion,
    Speech,
    Transcription,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Output {
    Diffusion {
        resolution: DiffusionResolution,
        conditioned: bool,
    },
    Speech {
        sample_rate: u32,
        channels: u8,
        format: &'static str,
    },
    Transcript {
        seconds: f64,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum Stage {
    Queued,
    Conditioning,
    Encode,
    Denoise,
    Decode,
    Finalizing,
    Speech,
    Transcribe,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Observation {
    pub id: u64,
    pub output: Output,
    pub stage: Stage,
    pub elapsed: f64,
    pub progress_age: f64,
    pub steps: u64,
    pub total: u32,
    pub step_ns: u64,
    pub first_ns: u64,
    pub audio_ns: u64,
}

/// Aggregate HTTP telemetry. Local request details never cross the metrics endpoint.
#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(default)]
pub struct MediaSnapshot {
    pub layout: MediaLayout,
    pub image_output: bool,
    pub video_output: bool,
    pub audio_output: bool,
    pub speculative: bool,
    pub image_input: bool,
    pub video_input: bool,
    pub audio_input: bool,
    pub images_in: u64,
    pub clips_in: u64,
    pub frames_in: u64,
    pub audio_in_ns: u64,
    pub prepared_images: u64,
    pub payload_hits: u64,
    pub vision_gpu_ns: u64,
    pub audio_encode_gpu_ns: u64,
    pub first_response_seconds: Option<f64>,
    pub images_ready: u64,
    pub videos_ready: u64,
    pub audio_ready: u64,
    pub speech_ready: u64,
    pub transcripts_ready: u64,
    pub denoise_steps: u64,
    pub queued: usize,
    pub running: usize,
    pub finalizing: usize,
    pub oldest_wait_seconds: f64,
    #[serde(skip)]
    pub(super) jobs: Vec<Observation>,
    #[serde(skip)]
    pub(super) last: Option<(Observation, Instant)>,
}

#[derive(Default)]
struct Outputs {
    next_id: u64,
    jobs: Vec<Weak<Job>>,
    totals: MediaSnapshot,
    last_video: Option<(Output, u32, u64)>,
}

#[derive(Default)]
pub(super) struct MediaMetrics {
    images: AtomicU64,
    clips: AtomicU64,
    frames: AtomicU64,
    audio_ns: AtomicU64,
    vision_gpu_ns: AtomicU64,
    audio_gpu_ns: AtomicU64,
    steps: AtomicU64,
    outputs: Arc<Mutex<Outputs>>,
}

pub(super) struct Job {
    id: u64,
    output: Output,
    start: Instant,
    #[cfg(test)]
    test_elapsed_ns: AtomicU64,
    total: u32,
    outputs: Arc<Mutex<Outputs>>,
    admitted_ns: AtomicU64,
    expected_video_ns: Option<u64>,
    encoded: AtomicBool,
    decoded: AtomicBool,
    finished: AtomicBool,
    steps: AtomicU64,
    progress_ns: AtomicU64,
    step_ns: AtomicU64,
    first_ns: AtomicU64,
    audio_frames: AtomicU64,
}

impl Job {
    fn elapsed_ns(&self) -> u64 {
        #[cfg(test)]
        if let ns @ 1.. = self.test_elapsed_ns.load(Relaxed) {
            return ns;
        }
        (self.start.elapsed().as_nanos() as u64).max(1)
    }

    #[cfg(test)]
    pub(super) fn set_elapsed_ns(&self, ns: u64) {
        assert!(ns > 0);
        self.test_elapsed_ns.store(ns, Relaxed);
    }

    pub fn admitted(&self) {
        let now = self.elapsed_ns();
        self.progress_ns.store(now, Relaxed);
        self.admitted_ns.store(now, Release);
    }

    fn service_ns(&self, elapsed: u64) -> Option<u64> {
        let start = self.admitted_ns.load(Acquire);
        (start != 0).then(|| elapsed.saturating_sub(start))
    }

    pub(super) fn video_timing(&self) -> Option<(u64, u64)> {
        let expected = self.expected_video_ns?;
        Some((self.service_ns(self.elapsed_ns())?, expected))
    }

    // Only the model worker writes diffusion progress. It never locks the registry.
    pub fn completed(&self, kind: GraphKind, steps: u32) {
        let now = self.elapsed_ns();
        let previous = self.progress_ns.swap(now, Relaxed);
        match kind {
            GraphKind::DiffusionEncode => self.encoded.store(true, Release),
            GraphKind::DiffusionDenoise => {
                if steps > 1 {
                    self.step_ns.store(now.saturating_sub(previous), Relaxed);
                }
                self.steps.store(steps.into(), Release);
            }
            GraphKind::DiffusionDecode => self.decoded.store(true, Release),
            _ => {}
        }
    }

    fn offered(&self) {
        let now = self.elapsed_ns();
        let _ = self.first_ns.compare_exchange(0, now, Relaxed, Relaxed);
        self.progress_ns.store(now, Relaxed);
    }

    pub fn audio(&self, frames_per_channel: usize) {
        if frames_per_channel == 0 {
            return;
        }
        self.audio_frames
            .fetch_add(frames_per_channel as u64, Relaxed);
        self.offered();
    }

    pub fn first_text(&self) {
        self.offered();
    }

    pub fn finish(&self) {
        let elapsed = self.elapsed_ns();
        let mut outputs = self.outputs.lock().unwrap_or_else(|e| e.into_inner());
        if self.finished.swap(true, Relaxed) {
            return;
        }
        let totals = &mut outputs.totals;
        match self.output {
            Output::Diffusion { resolution, .. } => match resolution.output_kind {
                DiffusionOutputKind::Image { .. } => totals.images_ready += 1,
                DiffusionOutputKind::Video { .. } => totals.videos_ready += 1,
                DiffusionOutputKind::Audio { .. } => totals.audio_ready += 1,
            },
            Output::Speech { .. } => totals.speech_ready += 1,
            Output::Transcript { .. } => totals.transcripts_ready += 1,
        }
        totals.last = Some((self.observe(), Instant::now()));
        if let Output::Diffusion { resolution, .. } = self.output
            && matches!(resolution.output_kind, DiffusionOutputKind::Video { .. })
            && let Some(ns) = self.service_ns(elapsed).filter(|&ns| ns > 0)
        {
            outputs.last_video = Some((self.output, self.total, ns));
        }
    }

    pub(super) fn observe(&self) -> Observation {
        // Read in reverse publication order. Seeing decode also makes the worker's
        // last step visible, and seeing a step makes encode and admission visible.
        let decoded = self.decoded.load(Acquire);
        let steps = self.steps.load(Acquire);
        let encoded = self.encoded.load(Acquire);
        let stage = match self.output {
            Output::Speech { .. } => Stage::Speech,
            Output::Transcript { .. } => Stage::Transcribe,
            Output::Diffusion { .. } if self.admitted_ns.load(Acquire) == 0 => Stage::Queued,
            Output::Diffusion { .. } if decoded => Stage::Finalizing,
            Output::Diffusion { .. } if steps >= self.total.into() => Stage::Decode,
            Output::Diffusion { .. } if encoded => Stage::Denoise,
            Output::Diffusion {
                conditioned: true, ..
            } => Stage::Conditioning,
            Output::Diffusion { .. } => Stage::Encode,
        };
        let elapsed = self.elapsed_ns();
        let sample_rate = match self.output {
            Output::Speech { sample_rate, .. } => sample_rate,
            Output::Diffusion { resolution, .. } => match resolution.output_kind {
                DiffusionOutputKind::Audio { sample_rate, .. } => sample_rate,
                _ => 0,
            },
            Output::Transcript { .. } => 0,
        };
        let audio_ns = (self.audio_frames.load(Relaxed) as u128 * 1_000_000_000)
            .checked_div(sample_rate.into())
            .unwrap_or(0) as u64;
        Observation {
            id: self.id,
            output: self.output,
            stage,
            elapsed: elapsed as f64 / 1e9,
            progress_age: elapsed.saturating_sub(self.progress_ns.load(Relaxed)) as f64 / 1e9,
            steps,
            total: self.total,
            step_ns: self.step_ns.load(Relaxed),
            first_ns: self.first_ns.load(Relaxed),
            audio_ns,
        }
    }
}

impl MediaMetrics {
    fn begin(&self, output: Output, start: Instant, total: u32) -> Arc<Job> {
        let mut outputs = self.outputs.lock().unwrap_or_else(|e| e.into_inner());
        outputs.next_id += 1;
        let job = Arc::new(Job {
            id: outputs.next_id,
            output,
            start,
            #[cfg(test)]
            test_elapsed_ns: AtomicU64::default(),
            total,
            outputs: self.outputs.clone(),
            admitted_ns: AtomicU64::default(),
            // Pin the estimate at submission so another completion cannot move it mid-job.
            expected_video_ns: outputs.last_video
                .filter(|&(kind, steps, _)| kind == output && steps == total)
                .map(|(_, _, ns)| ns),
            encoded: AtomicBool::default(),
            decoded: AtomicBool::default(),
            finished: AtomicBool::default(),
            steps: AtomicU64::default(),
            progress_ns: AtomicU64::default(),
            step_ns: AtomicU64::default(),
            first_ns: AtomicU64::default(),
            audio_frames: AtomicU64::default(),
        });
        outputs.jobs.retain(|entry| entry.strong_count() != 0);
        outputs.jobs.push(Arc::downgrade(&job));
        job
    }

    pub fn diffusion(&self, req: &DiffusionRequest, resolution: DiffusionResolution) -> Arc<Job> {
        self.begin(
            Output::Diffusion {
                resolution,
                conditioned: !req.vision_images.is_empty(),
            },
            Instant::now(),
            req.total_steps,
        )
    }

    pub fn speech(
        &self,
        start: Instant,
        sample_rate: u32,
        channels: u8,
        format: &'static str,
    ) -> Arc<Job> {
        self.begin(
            Output::Speech {
                sample_rate,
                channels,
                format,
            },
            start,
            0,
        )
    }

    pub fn transcription(&self, seconds: f64, start: Instant) -> Arc<Job> {
        self.begin(Output::Transcript { seconds }, start, 0)
    }

    pub fn inputs(&self, images: u64, clips: u64, frames: u64, audio_ns: u64) {
        self.images.fetch_add(images, Relaxed);
        self.clips.fetch_add(clips, Relaxed);
        self.frames.fetch_add(frames, Relaxed);
        self.audio_ns.fetch_add(audio_ns, Relaxed);
    }

    pub fn graph(&self, kind: GraphKind, timing: ExecutionTiming) {
        let target = match kind {
            GraphKind::Vision => &self.vision_gpu_ns,
            GraphKind::AudioEncode => &self.audio_gpu_ns,
            _ => return,
        };
        target.store(
            timing.gpu_ns.into_iter().flatten().max().unwrap_or(0),
            Relaxed,
        );
    }

    pub fn step(&self) {
        self.steps.fetch_add(1, Relaxed);
    }

    pub fn snapshot(&self) -> MediaSnapshot {
        let outputs = self.outputs.lock().unwrap_or_else(|e| e.into_inner());
        let mut sample = outputs.totals.clone();
        sample.images_in = self.images.load(Relaxed);
        sample.clips_in = self.clips.load(Relaxed);
        sample.frames_in = self.frames.load(Relaxed);
        sample.audio_in_ns = self.audio_ns.load(Relaxed);
        sample.vision_gpu_ns = self.vision_gpu_ns.load(Relaxed);
        sample.audio_encode_gpu_ns = self.audio_gpu_ns.load(Relaxed);
        sample.denoise_steps = self.steps.load(Relaxed);
        for job in outputs.jobs.iter().filter_map(Weak::upgrade) {
            if job.finished.load(Relaxed) {
                continue;
            }
            let observation = job.observe();
            match observation.stage {
                Stage::Queued => {
                    sample.queued += 1;
                    sample.oldest_wait_seconds =
                        sample.oldest_wait_seconds.max(observation.elapsed);
                }
                Stage::Finalizing => sample.finalizing += 1,
                _ => sample.running += 1,
            }
            sample.jobs.push(observation);
        }
        drop(outputs);
        // Keep the oldest running output visible even when an earlier request is waiting.
        sample.jobs.sort_by_key(|job| job.stage == Stage::Queued);
        sample
    }
}

impl HttpState {
    pub(super) fn media_layout(&self) -> Option<MediaLayout> {
        let caps = &self.capabilities;
        let input = caps.accepts(Modality::Image)
            || caps.accepts(Modality::Video)
            || caps.accepts(Modality::Audio);
        let diffusion = self.runtime.diffusion_catalog().is_some();
        Some(if caps.is_dedicated_audio_transcription() {
            MediaLayout::Transcription
        } else if caps.produces(Modality::Text) && (diffusion || caps.serves_audio_speech()) {
            MediaLayout::Omni
        } else if caps.default_streaming_audio_output().is_some() {
            MediaLayout::Speech
        } else if diffusion {
            MediaLayout::Diffusion
        } else if input && caps.produces(Modality::Text) {
            MediaLayout::VisionChat
        } else {
            return None;
        })
    }

    pub(super) fn media_snapshot(
        &self,
        layout: MediaLayout,
        stats: flare_selene::input::InputStats,
        preparation: crate::frontend::images::ImagePreparationCounts,
        first_response_seconds: Option<f64>,
    ) -> MediaSnapshot {
        let caps = &self.capabilities;
        let metrics = self.runtime.metrics();
        let mut sample = metrics.media.snapshot();
        sample.layout = layout;
        sample.image_output = caps.produces(Modality::Image);
        sample.video_output = caps.serves_video();
        sample.audio_output = caps.serves_audio_speech();
        sample.image_input = caps.accepts(Modality::Image);
        sample.video_input = caps.accepts(Modality::Video);
        sample.audio_input = caps.accepts(Modality::Audio);
        sample.speculative = metrics
            .scheduler_trace
            .catalog
            .get()
            .is_some_and(|graphs| graphs.iter().any(|g| g.kind == GraphKind::Speculative));
        sample.first_response_seconds = first_response_seconds;
        sample.prepared_images = preparation.prepared_images;
        sample.payload_hits = stats.payload_hits;
        sample
    }
}

#[cfg(test)]
pub(super) fn test_video_job(media: &MediaMetrics) -> Arc<Job> {
    media.begin(
        Output::Diffusion {
            resolution: DiffusionResolution {
                width: 640,
                height: 360,
                patch_tokens: 256,
                output_kind: DiffusionOutputKind::Video {
                    frames: 24,
                    fps: 24,
                    has_audio: false,
                },
            },
            conditioned: false,
        },
        Instant::now(),
        8,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::server::dashboard::WorkerView;
    use crate::server::view::{
        History, Snapshot,
        ratatui::{Terminal, backend::TestBackend},
    };
    use std::time::Duration;

    #[test]
    fn video_estimate_uses_only_a_finished_matching_output_and_excludes_queue_time() {
        let media = MediaMetrics::default();
        let first = test_video_job(&media);
        let output = first.output;
        assert_eq!(first.service_ns(100), None);
        first.set_elapsed_ns(100);
        first.admitted();
        let queued = test_video_job(&media);
        first.set_elapsed_ns(170);
        first.finish();
        first.set_elapsed_ns(240);
        first.finish();
        assert_eq!(queued.expected_video_ns, None);
        let next = test_video_job(&media);
        assert_eq!(next.expected_video_ns, Some(70));
        assert_eq!(next.video_timing(), None);
        next.set_elapsed_ns(100);
        next.admitted();
        assert_eq!(next.video_timing(), Some((0, 70)));
        assert_eq!(media.begin(output, Instant::now(), 4).expected_video_ns, None);
        let Output::Diffusion { resolution, .. } = output else { unreachable!() };
        let edit = Output::Diffusion { resolution, conditioned: true };
        assert_eq!(media.begin(edit, Instant::now(), 8).expected_video_ns, None);
    }

    fn image(metrics: &MediaMetrics) -> Arc<Job> {
        let resolution = DiffusionResolution {
            width: 1024,
            height: 768,
            patch_tokens: 768,
            output_kind: DiffusionOutputKind::Image { channels: 3 },
        };
        metrics.begin(
            Output::Diffusion {
                resolution,
                conditioned: false,
            },
            Instant::now(),
            2,
        )
    }

    #[test]
    fn finishing_is_distinct_from_last_step_and_cancelled_jobs_disappear() {
        let media = MediaMetrics::default();
        let waiting = image(&media);
        let active = image(&media);
        active.admitted();
        active.completed(GraphKind::DiffusionEncode, 0);
        active.completed(GraphKind::DiffusionDenoise, 1);
        let sample = media.snapshot();
        assert_eq!((sample.queued, sample.running), (1, 1));
        assert_eq!(sample.jobs[0].stage, Stage::Denoise);
        assert_eq!(sample.jobs[0].steps, 1);
        drop(waiting);
        active.completed(GraphKind::DiffusionDenoise, 2);
        assert_eq!(media.snapshot().jobs[0].stage, Stage::Decode);
        active.completed(GraphKind::DiffusionDecode, 2);
        let sample = media.snapshot();
        assert_eq!(
            (sample.finalizing, sample.queued, sample.images_ready),
            (1, 0, 0)
        );
        let json = serde_json::to_value(&sample).unwrap();
        assert!(json.get("jobs").is_none());
        active.finish();
        active.finish();
        let sample = media.snapshot();
        assert_eq!(sample.images_ready, 1);
        assert!(sample.jobs.is_empty());
        assert!(serde_json::to_value(&sample).unwrap().get("last").is_none());
    }

    #[test]
    fn speech_duration_counts_frames_and_first_audio_once() {
        let metrics = MediaMetrics::default();
        let stream = metrics.speech(
            Instant::now() - Duration::from_secs(2),
            24_000,
            2,
            "audio/pcm",
        );
        stream.audio(0);
        assert_eq!(metrics.snapshot().jobs[0].first_ns, 0);
        stream.audio(24_000);
        let first = metrics.snapshot().jobs[0].first_ns;
        assert!(first >= 2_000_000_000);
        stream.audio(12_000);
        let sample = metrics.snapshot();
        assert_eq!(sample.jobs[0].audio_ns, 1_500_000_000);
        assert_eq!(sample.jobs[0].first_ns, first);
        drop(stream);
        assert_eq!(metrics.snapshot().speech_ready, 0);
    }

    #[test]
    fn overview_renders_mixed_work_and_expires_short_lived_results() {
        let start = Instant::now();
        let metrics = crate::server::metrics::Metrics::default();
        let worker = WorkerView::new(start);
        let mut history = History::new(start, Snapshot::default());
        let panel = |history: &History, w, h| {
            let mut terminal = Terminal::new(TestBackend::new(w, h)).unwrap();
            terminal
                .draw(|frame| {
                    crate::server::dashboard::render_overview(
                        frame,
                        history,
                        &worker,
                        &metrics,
                        frame.area(),
                    )
                })
                .unwrap();
            terminal
                .backend()
                .buffer()
                .content
                .iter()
                .map(|cell| cell.symbol())
                .collect::<String>()
        };
        let job = image(&metrics.media);
        job.admitted();
        job.completed(GraphKind::DiffusionEncode, 0);
        job.completed(GraphKind::DiffusionDenoise, 1);
        let sample = |layout| MediaSnapshot {
            layout,
            image_input: true,
            image_output: true,
            ..metrics.media.snapshot()
        };
        history.sample_media(start, Some(sample(MediaLayout::Omni)));
        for (w, h) in [(120, 32), (64, 22), (48, 16), (1, 1), (0, 0)] {
            let content = panel(&history, w, h);
            if w >= 48 {
                assert!(content.contains("Denoise 1/2"), "{content}");
            }
            if w >= 64 {
                for label in ["PREFILL", "GENERATION", "MEDIA INPUT", "IMAGE OUTPUT"] {
                    assert!(content.contains(label), "{content}");
                }
            }
            assert!(!content.contains("VERIFY"));
        }
        let mut vision = sample(MediaLayout::VisionChat);
        vision.speculative = true;
        history.sample_media(start, Some(vision));
        let compact = panel(&history, 60, 14);
        assert!(compact.contains("VERIFY 0.0 steps/s"), "{compact}");
        history.sample_media(start, Some(sample(MediaLayout::Omni)));
        job.finish();
        history.sample_media(
            start + Duration::from_secs(1),
            Some(sample(MediaLayout::Omni)),
        );
        assert!(panel(&history, 100, 30).contains("Ready 1 / 60s"));
        history.sample_media(
            start + Duration::from_secs(62),
            Some(sample(MediaLayout::Omni)),
        );
        assert!(panel(&history, 100, 30).contains("Ready 0 / 60s"));
        for (layout, label) in [
            (MediaLayout::Diffusion, "DENOISE"),
            (MediaLayout::Speech, "PLAYBACK"),
            (MediaLayout::Transcription, "TRANSCRIPT"),
            (MediaLayout::VisionChat, "FIRST RESPONSE"),
        ] {
            history.sample_media(start + Duration::from_secs(63), Some(sample(layout)));
            let content = panel(&history, 80, 22);
            assert!(content.contains(label), "{content}");
            if layout == MediaLayout::Diffusion {
                assert!(!content.contains("KV TOKENS"));
            }
        }
    }
}
