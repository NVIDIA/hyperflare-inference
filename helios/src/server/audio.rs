/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! OpenAI & vLLM-Omni Audio HTTP API (`/v1/audio/speech`, `/v1/audio/voices`,
//! `/v1/audio/transcriptions`, `/v1/audio/translations`) backed by autoregressive
//! or standalone diffusion `AUDIO_PCM_F32` outputs, `AUDIO_ENCODE` input graphs,
//! and a filesystem voice store.

use std::collections::HashMap;
use std::collections::hash_map::RandomState;
use std::fs::{self, OpenOptions};
use std::hash::{BuildHasher, Hasher};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use axum::{
    Extension, Json,
    body::Body,
    extract::{FromRequest, Multipart, Path as AxumPath, Request, State},
    http::{HeaderMap, StatusCode, header},
    response::{IntoResponse, Response},
};
use base64::Engine;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::{
    HttpState, ServingRuntime,
    diffusion_runtime::{DiffusionEvent, DiffusionRequest},
    protocol::Protocol,
    runtime::{GenerationEvent, ModelRuntime, Prompt},
};
use crate::{
    AdmissionError, Error, ExecutionError, Result,
    model::{
        CoreParameters, PreparedAudioInput, PromptData, SamplingParameters, SamplingRange,
        SpeechCapabilities, TranscriptionCapabilities,
        contract::{AudioInputCapabilities, TranscriptionFrontendContract},
    },
};

/// Maximum aggregate bytes retained in the custom voice store (1 GiB).
pub const DEFAULT_VOICE_STORE_MAX_BYTES: u64 = 1 << 30;
/// Maximum number of stored custom voices.
pub const DEFAULT_VOICE_STORE_MAX_VOICES: usize = 256;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VoiceRecord {
    pub id: String,
    pub object: String,
    pub name: String,
    pub created_at: u64,
    pub sample_rate: u32,
    pub channels: u8,
    pub samples: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ref_text: Option<String>,
}

#[derive(Default)]
struct VoiceNameIndex {
    name_to_id: HashMap<String, String>,
    generation: u64,
}

/// Filesystem-indexed store for uploaded zero-shot voice-cloning references.
///
/// Each voice is persisted as `<dir>/<id>.json` and `<dir>/<id>.wav`.
pub struct VoiceStore {
    dir: PathBuf,
    max_bytes: u64,
    max_voices: usize,
    run_nonce: u32,
    counter: AtomicU64,
    write_lock: Mutex<()>,
    name_index: Mutex<VoiceNameIndex>,
}

static TEMP_FILE_COUNTER: AtomicU64 = AtomicU64::new(1);

impl VoiceStore {
    pub fn new(dir: PathBuf) -> Result<Self> {
        fs::create_dir_all(&dir)
            .map_err(|e| Error::from(format!("failed to create audio voices directory: {e}")))?;
        let mut hasher = RandomState::new().build_hasher();
        hasher.write_u32(std::process::id());
        hasher.write_u128(
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos()),
        );
        let run_nonce = hasher.finish() as u32;
        Ok(Self {
            dir,
            max_bytes: DEFAULT_VOICE_STORE_MAX_BYTES,
            max_voices: DEFAULT_VOICE_STORE_MAX_VOICES,
            run_nonce,
            counter: AtomicU64::new(1),
            write_lock: Mutex::new(()),
            name_index: Mutex::new(VoiceNameIndex::default()),
        })
    }

    fn next_id(&self) -> String {
        let now = unix_now_secs();
        let seq = self.counter.fetch_add(1, Ordering::Relaxed);
        format!("voice_{now:x}_{:08x}_{seq:04x}", self.run_nonce)
    }

    fn validate_id(id: &str) -> Result<()> {
        if !id.starts_with("voice_")
            || id.len() > 80
            || !id
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
        {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "invalid voice identifier",
            ));
        }
        Ok(())
    }

    fn validate_name(name: &str) -> Result<()> {
        let trimmed = name.trim();
        if trimmed.is_empty()
            || trimmed != name
            || name.contains('/')
            || name.contains('\\')
            || name.contains("..")
        {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "invalid voice name: must be non-empty and must not contain '/', '\\', or '..'",
            ));
        }
        Ok(())
    }

    fn meta_path(&self, id: &str) -> PathBuf {
        self.dir.join(format!("{id}.json"))
    }

    fn wav_path(&self, id: &str) -> PathBuf {
        self.dir.join(format!("{id}.wav"))
    }

    pub fn list(&self) -> Vec<VoiceRecord> {
        let mut out: Vec<VoiceRecord> = self
            .list_on_disk()
            .into_iter()
            .filter(|record| self.wav_path(&record.id).is_file())
            .collect();
        out.sort_by(|a, b| b.created_at.cmp(&a.created_at).then_with(|| a.id.cmp(&b.id)));
        out
    }

    #[cfg(test)]
    pub fn get(&self, id: &str) -> Result<Option<(VoiceRecord, PreparedAudioInput)>> {
        Self::validate_id(id)?;
        self.load_by_id(id)
    }

    /// Resolve a stored reference voice by its generated ID (`voice_...`) or user-chosen name.
    pub fn resolve(&self, id_or_name: &str) -> Result<Option<(VoiceRecord, PreparedAudioInput)>> {
        let key = id_or_name.trim();
        if key.is_empty() {
            return Ok(None);
        }
        if key.contains('/') || key.contains('\\') || key.contains("..") {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "invalid voice identifier",
            ));
        }
        if Self::validate_id(key).is_ok()
            && let Some(found) = self.load_by_id(key)?
        {
            return Ok(Some(found));
        }

        let (cached_id, mut scan_generation) = {
            let index = self.name_index.lock().unwrap_or_else(|e| e.into_inner());
            (index.name_to_id.get(key).cloned(), index.generation)
        };
        if let Some(id) = cached_id {
            if let Some(record) = self.read_metadata_by_id(&id)?
                && record.name == key
                && let Some(audio) = self.load_audio_by_id(&id)?
            {
                return Ok(Some((record, audio)));
            }
            let mut index = self.name_index.lock().unwrap_or_else(|e| e.into_inner());
            if index.name_to_id.get(key).is_some_and(|cur| cur == &id) {
                index.name_to_id.remove(key);
            }
            scan_generation = index.generation;
        }

        let Some((record, audio)) = self.find_by_name_on_disk(key)? else {
            return Ok(None);
        };
        let mut index = self.name_index.lock().unwrap_or_else(|e| e.into_inner());
        if index.generation == scan_generation {
            index.name_to_id.insert(record.name.clone(), record.id.clone());
        }
        Ok(Some((record, audio)))
    }

    fn read_metadata_by_id(&self, id: &str) -> Result<Option<VoiceRecord>> {
        let meta_path = self.meta_path(id);
        let Some(meta_bytes) = read_optional_file(&meta_path)
            .map_err(|e| Error::from(format!("failed to read voice metadata: {e}")))?
        else {
            return Ok(None);
        };
        let record: VoiceRecord = serde_json::from_slice(&meta_bytes)
            .map_err(|e| Error::from(format!("corrupt voice metadata: {e}")))?;
        if Self::validate_id(&record.id).is_err() || record.id != id {
            return Err(Error::from("corrupt voice metadata: identifier mismatch"));
        }
        Ok(Some(record))
    }

    fn load_audio_by_id(&self, id: &str) -> Result<Option<PreparedAudioInput>> {
        let wav_path = self.wav_path(id);
        let Some(wav_bytes) = read_optional_file(&wav_path)
            .map_err(|e| Error::from(format!("failed to read voice audio: {e}")))?
        else {
            return Ok(None);
        };
        let decoded = tinymp4::decode_wav(&wav_bytes)
            .map_err(|e| Error::from(format!("corrupt stored voice WAV: {e}")))?;
        let channels = usize::from(decoded.channels);
        if channels == 0
            || decoded.sample_rate == 0
            || !decoded.planar.len().is_multiple_of(channels)
        {
            return Err(Error::from("corrupt stored voice WAV geometry"));
        }
        let samples_per_channel = decoded.planar.len() / channels;
        if samples_per_channel < 16 {
            return Err(Error::from("corrupt stored voice WAV: fewer than 16 samples"));
        }
        Ok(Some(PreparedAudioInput {
            sample_rate: decoded.sample_rate,
            channels: decoded.channels,
            samples_per_channel,
            planar: decoded.planar,
        }))
    }

    fn load_by_id(&self, id: &str) -> Result<Option<(VoiceRecord, PreparedAudioInput)>> {
        let Some(record) = self.read_metadata_by_id(id)? else {
            return Ok(None);
        };
        let Some(audio) = self.load_audio_by_id(id)? else {
            return Ok(None);
        };
        Ok(Some((record, audio)))
    }

    fn find_by_name_on_disk(&self, name: &str) -> Result<Option<(VoiceRecord, PreparedAudioInput)>> {
        let Ok(entries) = fs::read_dir(&self.dir) else {
            return Ok(None);
        };
        for entry in entries.flatten() {
            let path = entry.path();
            let Some(record) = Self::read_indexed_metadata(&path) else {
                continue;
            };
            if record.name != name {
                continue;
            }
            if let Some(audio) = self.load_audio_by_id(&record.id)? {
                return Ok(Some((record, audio)));
            }
        }
        Ok(None)
    }

    fn find_id_by_name_on_disk(&self, name: &str) -> Option<String> {
        let entries = fs::read_dir(&self.dir).ok()?;
        for entry in entries.flatten() {
            let path = entry.path();
            if let Some(record) = Self::read_indexed_metadata(&path)
                && record.name == name
            {
                return Some(record.id);
            }
        }
        None
    }

    fn read_indexed_metadata(path: &Path) -> Option<VoiceRecord> {
        if path.extension().and_then(|e| e.to_str()) != Some("json") {
            return None;
        }
        let bytes = fs::read(path).ok()?;
        let record = serde_json::from_slice::<VoiceRecord>(&bytes).ok()?;
        if Self::validate_id(&record.id).is_err()
            || path.file_stem().and_then(|s| s.to_str()) != Some(record.id.as_str())
        {
            return None;
        }
        Some(record)
    }

    pub fn insert(
        &self,
        name: String,
        ref_text: Option<String>,
        audio: &PreparedAudioInput,
    ) -> Result<VoiceRecord> {
        Self::validate_name(&name)?;
        let _guard = self.write_lock.lock().unwrap_or_else(|e| e.into_inner());
        let existing = self.list_on_disk();
        if existing.iter().any(|r| r.name == name) {
            return Err(Error::admission(
                AdmissionError::Invalid,
                format!("a voice named {name:?} already exists"),
            ));
        }
        if existing.len() >= self.max_voices {
            return Err(Error::admission(
                AdmissionError::Capacity,
                "custom voice store is full; delete unused voices first",
            ));
        }
        let wav_bytes = tinymp4::encode_wav(tinymp4::AudioPcmF32 {
            sample_rate: audio.sample_rate,
            channels: audio.channels,
            planar: &audio.planar,
        })
        .map_err(|e| Error::from(format!("failed to encode reference WAV: {e}")))?;
        let current_bytes: u64 = existing
            .iter()
            .filter_map(|r| fs::metadata(self.wav_path(&r.id)).ok().map(|m| m.len()))
            .sum();
        if current_bytes.saturating_add(wav_bytes.len() as u64) > self.max_bytes {
            return Err(Error::admission(
                AdmissionError::Capacity,
                "custom voice store byte quota exceeded; delete unused voices first",
            ));
        }
        let mut id = self.next_id();
        for _ in 0..16 {
            if !self.wav_path(&id).exists() && !self.meta_path(&id).exists() {
                break;
            }
            id = self.next_id();
        }
        let wav_path = self.wav_path(&id);
        let meta_path = self.meta_path(&id);
        if wav_path.exists() || meta_path.exists() {
            return Err(Error::from("failed to allocate unique voice identifier"));
        }
        let record = VoiceRecord {
            id: id.clone(),
            object: "audio.voice".to_owned(),
            name,
            created_at: unix_now_secs(),
            sample_rate: audio.sample_rate,
            channels: audio.channels,
            samples: audio.samples_per_channel,
            ref_text,
        };
        let meta_bytes = serde_json::to_vec_pretty(&record)
            .map_err(|e| Error::from(format!("failed to serialize voice metadata: {e}")))?;
        atomic_write(&wav_path, &wav_bytes)?;
        if let Err(error) = atomic_write(&meta_path, &meta_bytes) {
            remove_voice_file(&wav_path);
            return Err(error);
        }
        {
            let mut index = self.name_index.lock().unwrap_or_else(|e| e.into_inner());
            index.generation = index.generation.wrapping_add(1);
            index.name_to_id.insert(record.name.clone(), record.id.clone());
        }
        Ok(record)
    }

    pub fn delete(&self, id_or_name: &str) -> Result<Option<String>> {
        if id_or_name.contains('/') || id_or_name.contains('\\') || id_or_name.contains("..") {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "invalid voice identifier",
            ));
        }
        let key = id_or_name.trim();
        if key.is_empty() {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "invalid voice identifier",
            ));
        }
        let _guard = self.write_lock.lock().unwrap_or_else(|e| e.into_inner());
        let mut stale_cached_id: Option<String> = None;
        let target_id = if Self::validate_id(key).is_ok()
            && (self.meta_path(key).is_file() || self.wav_path(key).is_file())
        {
            key.to_owned()
        } else {
            let cached = {
                let index = self.name_index.lock().unwrap_or_else(|e| e.into_inner());
                index.name_to_id.get(key).cloned()
            };
            let matched = cached.as_deref().and_then(|id| {
                self.read_metadata_by_id(id)
                    .ok()
                    .flatten()
                    .filter(|record| record.name == key)
                    .map(|record| record.id)
            });
            if matched.is_none() {
                stale_cached_id = cached;
            }
            match matched.or_else(|| self.find_id_by_name_on_disk(key)) {
                Some(id) => id,
                None => {
                    if let Some(stale) = stale_cached_id {
                        let mut index = self.name_index.lock().unwrap_or_else(|e| e.into_inner());
                        if index.name_to_id.get(key).is_some_and(|cur| cur == &stale) {
                            index.name_to_id.remove(key);
                        }
                    }
                    return Ok(None);
                }
            }
        };
        let meta_path = self.meta_path(&target_id);
        let wav_path = self.wav_path(&target_id);
        if !meta_path.is_file() && !wav_path.is_file() {
            return Ok(None);
        }
        {
            let mut index = self.name_index.lock().unwrap_or_else(|e| e.into_inner());
            index.generation = index.generation.wrapping_add(1);
            index.name_to_id.retain(|_, id| id != &target_id);
        }
        remove_voice_file(&meta_path);
        remove_voice_file(&wav_path);
        {
            let mut index = self.name_index.lock().unwrap_or_else(|e| e.into_inner());
            index.generation = index.generation.wrapping_add(1);
            index.name_to_id.retain(|_, id| id != &target_id);
        }
        Ok(Some(target_id))
    }

    fn list_on_disk(&self) -> Vec<VoiceRecord> {
        let mut out = Vec::new();
        let Ok(entries) = fs::read_dir(&self.dir) else {
            return out;
        };
        for entry in entries.flatten() {
            if let Some(record) = Self::read_indexed_metadata(&entry.path()) {
                out.push(record);
            }
        }
        out
    }
}

fn read_optional_file(path: &Path) -> io::Result<Option<Vec<u8>>> {
    match fs::read(path) {
        Ok(bytes) => Ok(Some(bytes)),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
        #[cfg(windows)]
        Err(e) if e.kind() == io::ErrorKind::PermissionDenied => {
            // Windows reports `STATUS_DELETE_PENDING` as `ERROR_ACCESS_DENIED`
            // (os error 5) when an unlink handle is still closing. Retry
            // briefly so a concurrent external delete settles to `NotFound`
            // while persistent ACL denials still surface as errors.
            for attempt in 0..7 {
                if attempt == 0 {
                    std::thread::yield_now();
                } else {
                    std::thread::sleep(std::time::Duration::from_millis(1 << (attempt - 1)));
                }
                match fs::read(path) {
                    Ok(bytes) => return Ok(Some(bytes)),
                    Err(retry) if retry.kind() == io::ErrorKind::NotFound => return Ok(None),
                    Err(retry) if retry.kind() == io::ErrorKind::PermissionDenied => continue,
                    Err(retry) => return Err(retry),
                }
            }
            Err(e)
        }
        Err(e) => Err(e),
    }
}

fn remove_voice_file(path: &Path) {
    #[cfg(windows)]
    {
        // Rename the live path to an unindexed `.del` tombstone before
        // unlinking so concurrent readers never observe Windows
        // `STATUS_DELETE_PENDING` (`os error 5`) on `<id>.json` or `<id>.wav`.
        let parent = path.parent().unwrap_or_else(|| Path::new("."));
        let file_name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("voice");
        let seq = TEMP_FILE_COUNTER.fetch_add(1, Ordering::Relaxed);
        let tombstone = parent.join(format!(".{file_name}.{}.{seq}.del", std::process::id()));
        match fs::rename(path, &tombstone) {
            Ok(()) => {
                let _ = fs::remove_file(&tombstone);
                return;
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => return,
            Err(_) => {}
        }
    }
    let _ = fs::remove_file(path);
}

fn atomic_write(path: &Path, bytes: &[u8]) -> Result<()> {
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("voice");
    let seq = TEMP_FILE_COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp = parent.join(format!(".{file_name}.{}.{seq}.tmp", std::process::id()));
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&tmp)
        .map_err(|e| Error::from(format!("failed to create temp file: {e}")))?;
    let write_result = (|| -> Result<()> {
        file.write_all(bytes)
            .map_err(|e| Error::from(format!("failed to write temp file: {e}")))?;
        file.sync_all()
            .map_err(|e| Error::from(format!("failed to sync temp file: {e}")))?;
        Ok(())
    })();
    drop(file);
    if let Err(error) = write_result {
        let _ = fs::remove_file(&tmp);
        return Err(error);
    }
    if let Err(e) = fs::rename(&tmp, path) {
        let _ = fs::remove_file(&tmp);
        return Err(Error::from(format!("failed to rename temp file: {e}")));
    }
    Ok(())
}

fn unix_now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AudioResponseFormat {
    Wav,
    Pcm,
    Flac,
}

impl AudioResponseFormat {
    fn parse(raw: Option<&str>) -> Result<Self> {
        match raw.unwrap_or("wav").trim().to_ascii_lowercase().as_str() {
            "wav" => Ok(Self::Wav),
            "pcm" => Ok(Self::Pcm),
            "flac" => Ok(Self::Flac),
            "mp3" | "opus" | "aac" => Err(Error::admission(
                AdmissionError::Feature,
                "unsupported audio response_format; supported formats are wav, pcm, and flac",
            )),
            other => Err(Error::admission(
                AdmissionError::Invalid,
                format!("unknown audio response_format {other:?}"),
            )),
        }
    }

    fn content_type(self) -> &'static str {
        match self {
            Self::Wav => "audio/wav",
            Self::Pcm => "audio/pcm",
            Self::Flac => "audio/flac",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StreamFormat {
    Audio,
    Sse,
}

impl StreamFormat {
    fn parse(raw: Option<&str>) -> Result<Self> {
        match raw.unwrap_or("audio").trim().to_ascii_lowercase().as_str() {
            "audio" => Ok(Self::Audio),
            "sse" => Ok(Self::Sse),
            other => Err(Error::admission(
                AdmissionError::Invalid,
                format!("unsupported stream_format {other:?}; expected \"audio\" or \"sse\""),
            )),
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum VoiceSelector {
    Name(String),
    Object { id: String },
}

#[derive(Debug, Deserialize)]
struct SpeechRequest {
    #[serde(default)]
    model: Option<String>,
    input: String,
    #[serde(default)]
    voice: Option<VoiceSelector>,
    #[serde(default)]
    language: Option<String>,
    #[serde(default)]
    instructions: Option<String>,
    #[serde(default)]
    response_format: Option<String>,
    #[serde(default)]
    speed: Option<f32>,
    #[serde(default)]
    stream: Option<bool>,
    #[serde(default)]
    stream_format: Option<String>,
    #[serde(default)]
    ref_audio: Option<String>,
    #[serde(default)]
    ref_text: Option<String>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<i32>,
    #[serde(default)]
    repetition_penalty: Option<f32>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    max_tokens: Option<u32>,
    #[serde(default)]
    core_parameters: Option<CoreParameters>,
}

fn require_audio_speech(state: &HttpState) -> Result<()> {
    if !state.capabilities.serves_audio_speech() {
        return Err(Error::admission(
            AdmissionError::Feature,
            "audio speech generation is not supported by this model core",
        ));
    }
    Ok(())
}

fn resolve_speech_core_parameters(
    contract: &crate::model::PreparedContract,
    speed: Option<f32>,
    core_parameters: Option<CoreParameters>,
) -> Result<CoreParameters> {
    let mut requested_core_params = core_parameters.unwrap_or_default();
    if let Some(speed) = speed {
        if !speed.is_finite() || speed <= 0.0 {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "speed must be a positive finite number",
            ));
        }
        if contract.core_parameter("speed").is_some() {
            if let Some(&explicit) = requested_core_params.get("speed")
                && (explicit - speed).abs() > 1e-6
            {
                return Err(Error::admission(
                    AdmissionError::Invalid,
                    "speed and core_parameters.speed cannot specify different values",
                ));
            }
            requested_core_params.insert("speed".to_owned(), speed);
        } else if (speed - 1.0).abs() > 1e-4 {
            return Err(Error::admission(
                AdmissionError::Feature,
                "speed adjustment is not supported by this model core",
            ));
        }
    }
    contract
        .resolve_core_parameters(&requested_core_params)
        .map_err(|error| Error::admission(AdmissionError::Invalid, error.to_string()))
}

fn encode_buffered_audio(
    format: AudioResponseFormat,
    sample_rate: u32,
    channels: u8,
    planar: &[f32],
) -> Result<Vec<u8>> {
    match format {
        AudioResponseFormat::Wav => tinymp4::encode_wav(tinymp4::AudioPcmF32 {
            sample_rate,
            channels,
            planar,
        })
        .map_err(|e| Error::from(format!("WAV encode failed: {e}"))),
        AudioResponseFormat::Pcm => tinymp4::encode_pcm_s16le(sample_rate, channels, planar)
            .map_err(|e| Error::from(format!("PCM encode failed: {e}"))),
        AudioResponseFormat::Flac => {
            if planar.is_empty() {
                tinymp4::FlacStreamEncoder::new(sample_rate, channels)
                    .and_then(|e| e.header())
                    .map_err(|e| Error::from(format!("FLAC init failed: {e}")))
            } else {
                Ok(tinymp4::encode_verbatim_flac(tinymp4::AudioPcmF32 {
                    sample_rate,
                    channels,
                    planar,
                })
                .map_err(|e| Error::from(format!("FLAC encode failed: {e}")))?
                .to_standalone_flac())
            }
        }
    }
}

fn prepare_reference_audio_pcm(
    speech: &SpeechCapabilities,
    channels: u8,
    sample_rate: u32,
    planar: &[f32],
) -> Result<PreparedAudioInput> {
    if !speech.voice_cloning {
        return Err(Error::admission(
            AdmissionError::Feature,
            "voice cloning is not supported by this model core",
        ));
    }
    let ch_usize = usize::from(channels);
    if ch_usize == 0 || sample_rate == 0 || !planar.len().is_multiple_of(ch_usize) {
        return Err(Error::admission(
            AdmissionError::Invalid,
            "invalid reference audio PCM geometry",
        ));
    }
    let in_samples = planar.len() / ch_usize;
    let target_channels = usize::from(speech.audio_input_channels);
    if target_channels == 0 {
        return Err(Error::admission(
            AdmissionError::Invalid,
            "resampled reference audio geometry is invalid",
        ));
    }
    let resampled = if channels == speech.audio_input_channels
        && sample_rate == speech.audio_input_sample_rate
    {
        if in_samples < 16 || in_samples > speech.audio_input_max_samples {
            return Err(Error::admission(
                AdmissionError::Invalid,
                format!(
                    "reference audio length ({in_samples} samples at {} Hz) must be between 16 and {} samples",
                    speech.audio_input_sample_rate, speech.audio_input_max_samples
                ),
            ));
        }
        planar.to_vec()
    } else {
        if in_samples == 0
            || (in_samples as u128).saturating_mul(u128::from(speech.audio_input_sample_rate))
                > (speech.audio_input_max_samples as u128)
                    .saturating_add(2)
                    .saturating_mul(u128::from(sample_rate))
        {
            return Err(Error::admission(
                AdmissionError::Invalid,
                format!(
                    "reference audio length exceeds maximum {} samples at {} Hz",
                    speech.audio_input_max_samples, speech.audio_input_sample_rate
                ),
            ));
        }
        tinymp4::resample_planar_f32(
            planar,
            channels,
            sample_rate,
            speech.audio_input_channels,
            speech.audio_input_sample_rate,
        )
        .map_err(|e| {
            Error::admission(
                AdmissionError::Invalid,
                format!("failed to resample reference audio: {e}"),
            )
        })?
    };
    if !resampled.len().is_multiple_of(target_channels) {
        return Err(Error::admission(
            AdmissionError::Invalid,
            "resampled reference audio geometry is invalid",
        ));
    }
    let samples = resampled.len() / target_channels;
    if samples < 16 || samples > speech.audio_input_max_samples {
        return Err(Error::admission(
            AdmissionError::Invalid,
            format!(
                "reference audio length ({samples} samples at {} Hz) must be between 16 and {} samples",
                speech.audio_input_sample_rate, speech.audio_input_max_samples
            ),
        ));
    }
    Ok(PreparedAudioInput {
        sample_rate: speech.audio_input_sample_rate,
        channels: speech.audio_input_channels,
        planar: resampled,
        samples_per_channel: samples,
    })
}

fn decode_and_prepare_reference_audio(
    speech: &SpeechCapabilities,
    wav_bytes: &[u8],
) -> Result<PreparedAudioInput> {
    if !speech.voice_cloning {
        return Err(Error::admission(
            AdmissionError::Feature,
            "voice cloning is not supported by this model core",
        ));
    }
    let decoded = tinymp4::decode_wav(wav_bytes).map_err(|e| {
        Error::admission(
            AdmissionError::Invalid,
            format!("invalid reference WAV audio: {e}"),
        )
    })?;
    prepare_reference_audio_pcm(
        speech,
        decoded.channels,
        decoded.sample_rate,
        &decoded.planar,
    )
}

async fn resolve_stored_voice(
    state: &HttpState,
    speech: Option<&SpeechCapabilities>,
    id: &str,
    not_found_prefix: &str,
) -> Result<(VoiceRecord, PreparedAudioInput)> {
    let speech = speech.filter(|s| s.voice_cloning).cloned().ok_or_else(|| {
        Error::admission(
            AdmissionError::Feature,
            "voice cloning is not supported by this model core",
        )
    })?;
    let store = state.voice_store.clone().ok_or_else(|| {
        Error::admission(
            AdmissionError::Feature,
            "custom voice storage is not configured",
        )
    })?;
    let id_owned = id.to_owned();
    let label = not_found_prefix.to_owned();
    tokio::task::spawn_blocking(move || {
        let Some((record, raw_audio)) = store.resolve(&id_owned)? else {
            return Err(Error::admission(
                AdmissionError::Invalid,
                format!("{label} {id_owned:?} not found"),
            ));
        };
        let prepared = prepare_reference_audio_pcm(
            &speech,
            raw_audio.channels,
            raw_audio.sample_rate,
            &raw_audio.planar,
        )?;
        Ok((record, prepared))
    })
    .await
    .map_err(|e| Error::from(format!("voice lookup task failed: {e}")))?
}

fn decode_base64_audio(raw: &str) -> Result<Vec<u8>> {
    let trimmed = raw.trim();
    let payload = if let Some(rest) = trimmed.strip_prefix("data:") {
        let Some((_, b64)) = rest.split_once(";base64,") else {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "ref_audio data URI must be base64-encoded",
            ));
        };
        b64
    } else {
        trimmed
    };
    base64::engine::general_purpose::STANDARD
        .decode(payload)
        .map_err(|e| {
            Error::admission(
                AdmissionError::Invalid,
                format!("invalid base64 in ref_audio: {e}"),
            )
        })
}

fn error_response(error: &Error) -> Response {
    (super::status(error), Json(Protocol::Chat.failure(error))).into_response()
}

/// `GET /v1/audio/voices`
pub(super) async fn list_voices(State(state): State<Arc<HttpState>>) -> Response {
    if let Err(error) = require_audio_speech(&state) {
        return error_response(&error);
    }
    let ar_speech = state
        .capabilities
        .default_streaming_audio_output()
        .is_some();
    let speech = ar_speech
        .then(|| state.capabilities.speech.as_ref())
        .flatten();
    let uploaded = match state.voice_store.clone() {
        Some(store) => match tokio::task::spawn_blocking(move || store.list()).await {
            Ok(list) => list,
            Err(e) => return error_response(&Error::from(format!("voice list task failed: {e}"))),
        },
        None => Vec::new(),
    };
    let body = json!({
        "object": "list",
        "voices": uploaded,
        "languages": speech.map(|s| s.languages.clone()).unwrap_or_default(),
        "default_language": speech.map(|s| s.default_language.clone()).unwrap_or_default(),
        "supports_instructions": speech.is_some_and(|s| s.supports_instructions),
        "supports_ref_text": speech.is_some_and(|s| s.supports_ref_text),
        "voice_cloning": speech.is_some_and(|s| s.voice_cloning),
    });
    (StatusCode::OK, Json(body)).into_response()
}

const BODY_READ_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(60);

/// `POST /v1/audio/voices`
pub(super) async fn create_voice(
    State(state): State<Arc<HttpState>>,
    multipart: Multipart,
) -> Response {
    create_voice_with_timeout(state, multipart, BODY_READ_TIMEOUT).await
}

async fn create_voice_with_timeout(
    state: Arc<HttpState>,
    mut multipart: Multipart,
    body_read_timeout: std::time::Duration,
) -> Response {
    if let Err(error) = require_audio_speech(&state) {
        return error_response(&error);
    }
    let Some(speech) = state
        .capabilities
        .default_streaming_audio_output()
        .and_then(|_| state.capabilities.speech.as_ref())
        .filter(|s| s.voice_cloning)
        .cloned()
    else {
        return error_response(&Error::admission(
            AdmissionError::Feature,
            "voice cloning is not supported by this model core",
        ));
    };
    let Some(store) = state.voice_store.clone() else {
        return error_response(&Error::admission(
            AdmissionError::Feature,
            "custom voice storage is not configured",
        ));
    };

    let deadline = tokio::time::Instant::now() + body_read_timeout;
    let parsed_fields = tokio::time::timeout_at(deadline, async {
        let mut name: Option<String> = None;
        let mut audio_bytes: Option<Vec<u8>> = None;
        let mut ref_text: Option<String> = None;
        let mut total_bytes: usize = 0;

        loop {
            let field = match multipart.next_field().await {
                Ok(Some(field)) => field,
                Ok(None) => break,
                Err(e) => {
                    return Err(error_response(&Error::admission(
                        AdmissionError::Invalid,
                        format!("invalid multipart form data: {e}"),
                    )));
                }
            };
            let Some(field_name) = field.name().map(str::to_owned) else {
                return Err(error_response(&Error::admission(
                    AdmissionError::Invalid,
                    "multipart field is missing a name",
                )));
            };
            let bytes = match field.bytes().await {
                Ok(bytes) => bytes,
                Err(e) => {
                    return Err(error_response(&Error::admission(
                        AdmissionError::Invalid,
                        format!("failed reading multipart field {field_name:?}: {e}"),
                    )));
                }
            };
            total_bytes = total_bytes.saturating_add(bytes.len());
            if total_bytes > state.max_body_bytes {
                return Err(error_response(&Error::admission(
                    AdmissionError::Invalid,
                    "request body exceeds maximum allowed size",
                )));
            }
            match field_name.as_str() {
                "name" => match std::str::from_utf8(&bytes) {
                    Ok(text) => name = Some(text.trim().to_owned()),
                    Err(e) => {
                        return Err(error_response(&Error::admission(
                            AdmissionError::Invalid,
                            format!("invalid name: {e}"),
                        )));
                    }
                },
                "audio_sample" | "audio" => {
                    if audio_bytes.is_some() {
                        return Err(error_response(&Error::admission(
                            AdmissionError::Invalid,
                            "only one audio sample field is supported",
                        )));
                    }
                    audio_bytes = Some(bytes.to_vec());
                }
                "ref_text" => match std::str::from_utf8(&bytes) {
                    Ok(text) => {
                        let trimmed = text.trim().to_owned();
                        if !trimmed.is_empty() {
                            ref_text = Some(trimmed);
                        }
                    }
                    Err(e) => {
                        return Err(error_response(&Error::admission(
                            AdmissionError::Invalid,
                            format!("invalid ref_text: {e}"),
                        )));
                    }
                },
                // Accepted for OpenAI SDK compatibility; require valid UTF-8.
                "type" | "consent" => {
                    if let Err(e) = std::str::from_utf8(&bytes) {
                        return Err(error_response(&Error::admission(
                            AdmissionError::Invalid,
                            format!("invalid {field_name}: {e}"),
                        )));
                    }
                }
                other => {
                    return Err(error_response(&Error::admission(
                        AdmissionError::Invalid,
                        format!("unknown multipart field {other:?}"),
                    )));
                }
            }
        }
        Ok((name, audio_bytes, ref_text))
    })
    .await;
    let (name, audio_bytes, ref_text) = match parsed_fields {
        Ok(Ok(fields)) => fields,
        Ok(Err(response)) => return response,
        Err(_) => {
            return super::error(StatusCode::REQUEST_TIMEOUT, "request body read timed out");
        }
    };

    let Some(name) = name.filter(|n| !n.is_empty()) else {
        return error_response(&Error::admission(
            AdmissionError::Invalid,
            "name is required",
        ));
    };
    if let Err(error) = VoiceStore::validate_name(&name) {
        return error_response(&error);
    }
    let Some(wav_bytes) = audio_bytes.filter(|b| !b.is_empty()) else {
        return error_response(&Error::admission(
            AdmissionError::Invalid,
            "audio_sample is required",
        ));
    };
    if ref_text.is_some() && !speech.supports_ref_text {
        return error_response(&Error::admission(
            AdmissionError::Feature,
            "ref_text is not supported by this model core",
        ));
    }

    let inserted = tokio::task::spawn_blocking(move || {
        let prepared = decode_and_prepare_reference_audio(&speech, &wav_bytes)?;
        store.insert(name, ref_text, &prepared)
    })
    .await;
    match inserted {
        Ok(Ok(record)) => (StatusCode::OK, Json(record)).into_response(),
        Ok(Err(error)) => error_response(&error),
        Err(e) => error_response(&Error::from(format!("voice insert task failed: {e}"))),
    }
}

/// `DELETE /v1/audio/voices/{voice_id}`
pub(super) async fn delete_voice(
    State(state): State<Arc<HttpState>>,
    AxumPath(voice_id): AxumPath<String>,
) -> Response {
    if let Err(error) = require_audio_speech(&state) {
        return error_response(&error);
    }
    let Some(store) = state.voice_store.clone() else {
        return error_response(&Error::admission(
            AdmissionError::Feature,
            "custom voice storage is not configured",
        ));
    };
    let id_for_delete = voice_id.clone();
    let deleted = tokio::task::spawn_blocking(move || store.delete(&id_for_delete)).await;
    match deleted {
        Ok(Ok(Some(deleted_id))) => (
            StatusCode::OK,
            Json(json!({
                "id": deleted_id,
                "object": "audio.voice.deleted",
                "deleted": true,
            })),
        )
            .into_response(),
        Ok(Ok(None)) => (
            StatusCode::NOT_FOUND,
            Json(json!({
                "error": {
                    "message": format!("voice {voice_id:?} not found"),
                    "type": "invalid_request_error",
                    "code": "not_found",
                }
            })),
        )
            .into_response(),
        Ok(Err(error)) => error_response(&error),
        Err(e) => error_response(&Error::from(format!("voice delete task failed: {e}"))),
    }
}

/// `POST /v1/audio/speech`
pub(super) async fn create_speech(
    State(state): State<Arc<HttpState>>,
    Extension(model_catalog): Extension<Arc<super::models::ModelCatalog>>,
    Extension(ingress): Extension<Arc<tokio::sync::OwnedSemaphorePermit>>,
    request: Request,
) -> Response {
    create_speech_with_timeout(state, model_catalog, ingress, request, BODY_READ_TIMEOUT).await
}

async fn create_speech_with_timeout(
    state: Arc<HttpState>,
    model_catalog: Arc<super::models::ModelCatalog>,
    ingress: Arc<tokio::sync::OwnedSemaphorePermit>,
    request: Request,
    body_read_timeout: std::time::Duration,
) -> Response {
    let cache_write_policy = super::http::parse_cache_control_write_policy(request.headers());
    let body = match super::read_bounded_body(
        request.into_body(),
        state.max_body_bytes,
        body_read_timeout,
    )
    .await
    {
        Ok(bytes) => bytes,
        Err((status, message)) => {
            return super::error(status, message);
        }
    };
    let req: SpeechRequest = match serde_json::from_slice(&body) {
        Ok(req) => req,
        Err(e) => {
            return error_response(
                &Error::admission(AdmissionError::Invalid, format!("invalid JSON: {e}")),
            );
        }
    };
    match handle_speech(state, &model_catalog, ingress, req, cache_write_policy).await {
        Ok(response) => response,
        Err(error) => error_response(&error),
    }
}

fn default_speech_max_tokens(
    max_sequence_tokens: usize,
    prompt_tokens: usize,
    input_tokens: usize,
    per_input: u32,
    offset: u32,
) -> u32 {
    let remaining = max_sequence_tokens.saturating_sub(prompt_tokens).clamp(1, 4096);
    if per_input == 0 && offset == 0 {
        return remaining as u32;
    }
    input_tokens
        .saturating_mul(per_input as usize)
        .saturating_add(offset as usize)
        .clamp(1, remaining) as u32
}

async fn handle_speech(
    state: Arc<HttpState>,
    model_catalog: &super::models::ModelCatalog,
    ingress: Arc<tokio::sync::OwnedSemaphorePermit>,
    req: SpeechRequest,
    cache_write_policy: crate::cache::PrefixCacheWritePolicy,
) -> Result<Response> {
    require_audio_speech(&state)?;
    if let Some(model) = req.model.as_deref()
        && !model_catalog.accepts(model)
    {
        return Err(Error::admission(
            AdmissionError::Invalid,
            format!("unknown model {model:?}"),
        ));
    }
    if req.input.trim().is_empty() {
        return Err(Error::admission(
            AdmissionError::Invalid,
            "input text must not be empty",
        ));
    }

    let format = AudioResponseFormat::parse(req.response_format.as_deref())?;
    let stream_format = StreamFormat::parse(req.stream_format.as_deref())?;
    let streaming = req.stream.unwrap_or(false) || stream_format == StreamFormat::Sse;

    // When an omni core declares both AR streaming audio and standalone diffusion audio,
    // AR streaming speech takes precedence on `/v1/audio/speech`.
    if let (Some(audio_variant), ServingRuntime::Text { model: runtime, .. }) = (
        state.capabilities.default_streaming_audio_output().cloned(),
        &state.runtime,
    ) {
        return handle_ar_speech(
            state.clone(),
            runtime.clone(),
            audio_variant,
            ingress,
            req,
            format,
            stream_format,
            streaming,
            cache_write_policy,
        )
        .await;
    }

    if let Some(audio_variant) = state
        .capabilities
        .default_diffusion_audio_output()
        .cloned()
    {
        return handle_diffusion_speech(
            state,
            audio_variant,
            ingress,
            req,
            format,
            stream_format,
            streaming,
        )
        .await;
    }

    Err(Error::admission(
        AdmissionError::Feature,
        "no audio output variant declared by this model core",
    ))
}

#[allow(clippy::too_many_arguments)]
async fn handle_diffusion_speech(
    state: Arc<HttpState>,
    audio_variant: crate::model::AudioOutputVariant,
    ingress: Arc<tokio::sync::OwnedSemaphorePermit>,
    req: SpeechRequest,
    format: AudioResponseFormat,
    stream_format: StreamFormat,
    streaming: bool,
) -> Result<Response> {
    state.supports_audio_diffusion()?;

    if req.instructions.as_deref().is_some_and(|s| !s.is_empty()) {
        return Err(Error::admission(
            AdmissionError::Feature,
            "instructions are not supported for diffusion audio cores",
        ));
    }
    let has_voice = match &req.voice {
        Some(VoiceSelector::Object { .. }) => true,
        Some(VoiceSelector::Name(name)) => !name.trim().is_empty(),
        None => false,
    };
    if req.ref_audio.is_some() || has_voice {
        return Err(Error::admission(
            AdmissionError::Feature,
            "voice cloning is not supported by this model core",
        ));
    }
    if req
        .ref_text
        .as_deref()
        .map(str::trim)
        .is_some_and(|s| !s.is_empty())
    {
        return Err(Error::admission(
            AdmissionError::Feature,
            "ref_text is not supported for diffusion audio cores",
        ));
    }
    if req
        .language
        .as_deref()
        .map(str::trim)
        .is_some_and(|l| !l.is_empty())
    {
        return Err(Error::admission(
            AdmissionError::Feature,
            "language selection is not supported by this model core",
        ));
    }
    if req.temperature.is_some()
        || req.top_p.is_some()
        || req.top_k.is_some()
        || req.repetition_penalty.is_some()
        || req.max_tokens.is_some()
    {
        return Err(Error::admission(
            AdmissionError::Feature,
            "autoregressive token sampling parameters are not supported for diffusion audio cores",
        ));
    }

    let config = state.runtime.config();
    let core_parameters =
        resolve_speech_core_parameters(&config.contract, req.speed, req.core_parameters)?;
    let seed = req.seed.unwrap_or_else(super::images::os_random_seed);

    let catalog = state.runtime.diffusion_catalog().ok_or_else(|| {
        Error::admission(
            AdmissionError::Feature,
            "diffusion audio generation is not supported by this model core",
        )
    })?;
    let resolution_index = catalog.default_audio_resolution.ok_or_else(|| {
        Error::admission(
            AdmissionError::Feature,
            "no diffusion audio output variant declared by this model core",
        )
    })?;
    let total_steps = catalog.default_steps;
    let max_prompt_tokens = catalog
        .max_prompt_tokens()
        .min(config.limits.max_sequence_tokens);

    let frontend_permit = state.frontend_slots.clone().acquire_owned().await.map_err(|_| {
        Error::admission(
            AdmissionError::Unavailable,
            "server is shutting down",
        )
    })?;
    let frontend = state.frontend.clone();
    let prompt_text = req.input;
    let tokens = tokio::task::spawn_blocking(move || -> Result<Vec<u32>> {
        let _permit = frontend_permit;
        frontend.render_prompt(&prompt_text)
    })
    .await
    .map_err(|_| {
        Error::execution(
            ExecutionError::Worker,
            "frontend tokenization worker failed",
        )
    })?
    .map_err(|e| Error::admission(AdmissionError::Invalid, e.to_string()))?;
    if tokens.is_empty() {
        return Err(Error::admission(
            AdmissionError::Invalid,
            "input produced zero tokens",
        ));
    }
    let input_vocab = config.contract.input_vocabulary;
    if tokens.iter().any(|&t| (t as usize) >= input_vocab) {
        return Err(Error::admission(
            AdmissionError::Invalid,
            "prompt token exceeds model input vocabulary",
        ));
    }
    let rejected_tokens = &config.contract.frontend.rejected_tokens;
    if tokens.iter().any(|t| rejected_tokens.contains(t)) {
        return Err(Error::admission(
            AdmissionError::Invalid,
            "prompt contains an input token outside the prepared frontend contract",
        ));
    }
    if tokens.len() > max_prompt_tokens {
        return Err(Error::admission(
            AdmissionError::Context,
            format!(
                "input length ({} tokens) exceeds diffusion prompt capacity ({max_prompt_tokens})",
                tokens.len()
            ),
        ));
    }
    let prompt_token_count = tokens.len();

    let mut generation = state.generate_audio_diffusion(DiffusionRequest {
        prompt_tokens: tokens,
        prompt_positions: Vec::new(),
        vision_token_indices: Vec::new(),
        vision_images: Vec::new(),
        resolution_index,
        total_steps,
        seed,
        core_parameters,
        partial_images: 0,
    })?;

    let expected_sr = audio_variant.sample_rate;
    let expected_ch = audio_variant.channels;
    let mut headers = HeaderMap::new();
    headers.insert(
        "x-audio-sample-rate",
        expected_sr.to_string().parse().unwrap(),
    );
    headers.insert(
        "x-audio-channels",
        expected_ch.to_string().parse().unwrap(),
    );

    if !streaming {
        let _ingress = ingress;
        let mut decoded = None;
        while let Some(event) = generation.events.recv().await {
            match event {
                DiffusionEvent::Progress { .. } => {}
                DiffusionEvent::CompletedAudio(audio) => {
                    decoded = Some(audio);
                    break;
                }
                DiffusionEvent::Completed(_)
                | DiffusionEvent::CompletedVideo(_)
                | DiffusionEvent::Preview { .. } => {
                    return Err(Error::execution(
                        ExecutionError::Completion,
                        "diffusion audio generation received unexpected non-audio output",
                    ));
                }
                DiffusionEvent::Error(err) => return Err(err),
            }
        }
        let Some(audio) = decoded else {
            return Err(generation.failure());
        };
        if audio.sample_rate != expected_sr
            || audio.channels != expected_ch
            || expected_ch == 0
            || !audio.planar.len().is_multiple_of(usize::from(expected_ch))
        {
            return Err(Error::execution(
                ExecutionError::Completion,
                "diffusion audio geometry does not match declared variant",
            ));
        }
        let encoded = tokio::task::spawn_blocking(move || {
            encode_buffered_audio(format, expected_sr, expected_ch, &audio.planar)
        })
        .await
        .map_err(|_| Error::execution(ExecutionError::Worker, "audio encoding worker failed"))??;
        headers.insert(header::CONTENT_TYPE, format.content_type().parse().unwrap());
        headers.insert(
            header::CONTENT_LENGTH,
            encoded.len().to_string().parse().unwrap(),
        );
        state.touch_activity();
        return Ok((StatusCode::OK, headers, encoded).into_response());
    }

    if stream_format == StreamFormat::Sse {
        headers.insert(header::CONTENT_TYPE, "text/event-stream".parse().unwrap());
        headers.insert(header::CACHE_CONTROL, "no-cache".parse().unwrap());
        let stream_state = state.clone();
        let stream = async_stream::stream! {
            let _ingress = ingress;
            let mut terminal = false;
            while let Some(event) = generation.events.recv().await {
                match event {
                    DiffusionEvent::Progress { .. } => {}
                    DiffusionEvent::CompletedAudio(audio) => {
                        terminal = true;
                        if audio.sample_rate != expected_sr
                            || audio.channels != expected_ch
                            || expected_ch == 0
                            || !audio.planar.len().is_multiple_of(usize::from(expected_ch))
                        {
                            let payload = json!({
                                "type": "error",
                                "error": { "message": "diffusion audio geometry does not match declared variant" }
                            });
                            yield Ok::<_, std::io::Error>(format!("event: error\ndata: {payload}\n\n"));
                            break;
                        }
                        let encoded = tokio::task::spawn_blocking(move || {
                            encode_buffered_audio(format, expected_sr, expected_ch, &audio.planar)
                        })
                        .await;
                        match encoded {
                            Ok(Ok(bytes)) => {
                                if !bytes.is_empty() {
                                    let b64 = base64::engine::general_purpose::STANDARD.encode(&bytes);
                                    let delta = json!({
                                        "type": "speech.audio.delta",
                                        "audio": b64,
                                    });
                                    yield Ok::<_, std::io::Error>(format!("event: speech.audio.delta\ndata: {delta}\n\n"));
                                }
                                let done = json!({
                                    "type": "speech.audio.done",
                                    "usage": {
                                        "input_tokens": prompt_token_count,
                                        "output_tokens": 0,
                                        "total_tokens": prompt_token_count,
                                    }
                                });
                                yield Ok::<_, std::io::Error>(format!("event: speech.audio.done\ndata: {done}\n\n"));
                            }
                            Ok(Err(err)) => {
                                let payload = json!({
                                    "type": "error",
                                    "error": { "message": err.to_string() }
                                });
                                yield Ok::<_, std::io::Error>(format!("event: error\ndata: {payload}\n\n"));
                            }
                            Err(_) => {
                                let payload = json!({
                                    "type": "error",
                                    "error": { "message": "audio encoding worker failed" }
                                });
                                yield Ok::<_, std::io::Error>(format!("event: error\ndata: {payload}\n\n"));
                            }
                        }
                        break;
                    }
                    DiffusionEvent::Completed(_)
                    | DiffusionEvent::CompletedVideo(_)
                    | DiffusionEvent::Preview { .. } => {
                        terminal = true;
                        let payload = json!({
                            "type": "error",
                            "error": { "message": "diffusion audio generation received unexpected non-audio output" }
                        });
                        yield Ok::<_, std::io::Error>(format!("event: error\ndata: {payload}\n\n"));
                        break;
                    }
                    DiffusionEvent::Error(e) => {
                        terminal = true;
                        let payload = json!({
                            "type": "error",
                            "error": { "message": e.to_string() }
                        });
                        yield Ok::<_, std::io::Error>(format!("event: error\ndata: {payload}\n\n"));
                        break;
                    }
                }
            }
            if !terminal {
                let err = generation.failure();
                let payload = json!({
                    "type": "error",
                    "error": { "message": err.to_string() }
                });
                yield Ok::<_, std::io::Error>(format!("event: error\ndata: {payload}\n\n"));
            }
            stream_state.touch_activity();
        };
        return Ok((StatusCode::OK, headers, Body::from_stream(stream)).into_response());
    }

    headers.insert(header::CONTENT_TYPE, format.content_type().parse().unwrap());
    let stream_state = state.clone();
    let stream = async_stream::stream! {
        let _ingress = ingress;
        let mut finished = false;
        while let Some(event) = generation.events.recv().await {
            match event {
                DiffusionEvent::Progress { .. } => {}
                DiffusionEvent::CompletedAudio(audio) => {
                    finished = true;
                    if audio.sample_rate != expected_sr
                        || audio.channels != expected_ch
                        || expected_ch == 0
                        || !audio.planar.len().is_multiple_of(usize::from(expected_ch))
                    {
                        yield Err(std::io::Error::other("diffusion audio geometry does not match declared variant"));
                        break;
                    }
                    let encoded = tokio::task::spawn_blocking(move || {
                        encode_buffered_audio(format, expected_sr, expected_ch, &audio.planar)
                    })
                    .await;
                    match encoded {
                        Ok(Ok(bytes)) => {
                            if !bytes.is_empty() {
                                yield Ok::<_, std::io::Error>(bytes);
                            }
                        }
                        Ok(Err(err)) => {
                            yield Err(std::io::Error::other(err.to_string()));
                        }
                        Err(_) => {
                            yield Err(std::io::Error::other("audio encoding worker failed"));
                        }
                    }
                    break;
                }
                DiffusionEvent::Completed(_)
                | DiffusionEvent::CompletedVideo(_)
                | DiffusionEvent::Preview { .. } => {
                    finished = true;
                    yield Err(std::io::Error::other(
                        "diffusion audio generation received unexpected non-audio output",
                    ));
                    break;
                }
                DiffusionEvent::Error(e) => {
                    finished = true;
                    yield Err(std::io::Error::other(e.to_string()));
                    break;
                }
            }
        }
        if !finished {
            yield Err(std::io::Error::other(generation.failure().to_string()));
        }
        stream_state.touch_activity();
    };
    Ok((StatusCode::OK, headers, Body::from_stream(stream)).into_response())
}

#[allow(clippy::too_many_arguments)]
async fn handle_ar_speech(
    state: Arc<HttpState>,
    runtime: Arc<ModelRuntime>,
    audio_variant: crate::model::AudioOutputVariant,
    ingress: Arc<tokio::sync::OwnedSemaphorePermit>,
    req: SpeechRequest,
    format: AudioResponseFormat,
    stream_format: StreamFormat,
    streaming: bool,
    cache_write_policy: crate::cache::PrefixCacheWritePolicy,
) -> Result<Response> {
    let speech = state.capabilities.speech.as_ref();

    if req.instructions.as_deref().is_some_and(|s| !s.is_empty())
        && !speech.is_some_and(|s| s.supports_instructions)
    {
        return Err(Error::admission(
            AdmissionError::Feature,
            "instructions are not supported by this model core",
        ));
    }

    // Resolve reference audio from inline `ref_audio` or a registered voice in `voice_store`.
    let voice_cloning = speech.is_some_and(|s| s.voice_cloning);
    let mut audio_reference: Option<PreparedAudioInput> = None;
    let mut resolved_ref_text: Option<String> = req
        .ref_text
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);

    if let Some(ref_audio_b64) = req.ref_audio.as_deref() {
        let speech_owned = speech.cloned().ok_or_else(|| {
            Error::admission(
                AdmissionError::Feature,
                "voice cloning is not supported by this model core",
            )
        })?;
        let wav_bytes = decode_base64_audio(ref_audio_b64)?;
        let prepared = tokio::task::spawn_blocking(move || {
            decode_and_prepare_reference_audio(&speech_owned, &wav_bytes)
        })
        .await
        .map_err(|e| Error::from(format!("reference audio decode task failed: {e}")))??;
        audio_reference = Some(prepared);
    }

    let requested_voice = match req.voice {
        Some(VoiceSelector::Object { id }) => Some((id, "custom voice")),
        Some(VoiceSelector::Name(name)) if !name.trim().is_empty() => Some((name, "voice")),
        _ => None,
    };
    if let Some((voice_key, label)) = requested_voice {
        if audio_reference.is_some() {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "cannot specify both a registered voice and inline ref_audio",
            ));
        }
        let (record, audio) = resolve_stored_voice(&state, speech, &voice_key, label).await?;
        audio_reference = Some(audio);
        if resolved_ref_text.is_none() {
            resolved_ref_text = record.ref_text;
        }
    }

    if voice_cloning && audio_reference.is_none() {
        return Err(Error::admission(
            AdmissionError::Invalid,
            "reference audio is required: pass ref_audio or a registered voice",
        ));
    }

    if resolved_ref_text.is_some() && !speech.is_some_and(|s| s.supports_ref_text) {
        return Err(Error::admission(
            AdmissionError::Feature,
            "ref_text is not supported by this model core",
        ));
    }

    let mut language_index: Option<i32> = None;
    let requested_language = req
        .language
        .as_deref()
        .map(str::trim)
        .filter(|l| !l.is_empty());
    if let Some(s) = speech.filter(|s| !s.languages.is_empty()) {
        let lang = requested_language.unwrap_or(s.default_language.as_str());
        if !lang.is_empty() {
            let idx = s
                .languages
                .iter()
                .position(|l| l.eq_ignore_ascii_case(lang))
                .ok_or_else(|| {
                    Error::admission(
                        AdmissionError::Invalid,
                        format!("unsupported language {lang:?}"),
                    )
                })?;
            language_index = Some(idx as i32);
        }
    } else if requested_language.is_some() {
        return Err(Error::admission(
            AdmissionError::Feature,
            "language selection is not supported by this model core",
        ));
    }

    let core_parameters = resolve_speech_core_parameters(
        &runtime.config().contract,
        req.speed,
        req.core_parameters,
    )?;

    let defaults = &runtime.config().sampling_defaults;
    let ranges = &runtime.config().sampling_ranges;
    ranges.validate(defaults)?;
    let clamp_f32 = |name: &str, value: Option<f32>, default: f32, range: Option<SamplingRange<f32>>| -> Result<f32> {
        match value {
            None => Ok(default),
            Some(v) if !v.is_finite() => Err(Error::admission(
                AdmissionError::Invalid,
                format!("{name} must be a finite number"),
            )),
            Some(v) => {
                let r = range.unwrap_or_else(|| SamplingRange::fixed(default));
                Ok(v.clamp(r.min, r.max))
            }
        }
    };
    let top_k_range = ranges
        .top_k
        .unwrap_or_else(|| SamplingRange::fixed(defaults.top_k));
    let sampling = SamplingParameters {
        seed: req.seed.unwrap_or(defaults.seed),
        temperature: clamp_f32("temperature", req.temperature, defaults.temperature, ranges.temperature)?,
        top_k: req
            .top_k
            .map_or(defaults.top_k, |v| v.clamp(top_k_range.min, top_k_range.max)),
        top_p: clamp_f32("top_p", req.top_p, defaults.top_p, ranges.top_p)?,
        min_p: defaults.min_p,
        repetition_penalty: clamp_f32(
            "repetition_penalty",
            req.repetition_penalty,
            defaults.repetition_penalty,
            ranges.repetition_penalty,
        )?,
        presence_penalty: defaults.presence_penalty,
        frequency_penalty: defaults.frequency_penalty,
    };
    sampling.validate()?;

    let instructions = req.instructions.as_deref().filter(|s| !s.is_empty());
    let ref_text = resolved_ref_text.as_deref().filter(|s| !s.is_empty());
    let conditioned = match (instructions, ref_text) {
        (Some(inst), Some(text)) => Some(format!("{inst}\n{text}\n{}", req.input)),
        (Some(prefix), None) | (None, Some(prefix)) => Some(format!("{prefix}\n{}", req.input)),
        (None, None) => None,
    };
    let encode = |text: &str| {
        state.frontend.tokenizer().encode(text, true).map_err(|e| {
            Error::admission(AdmissionError::Invalid, format!("tokenization failed: {e}"))
        })
    };
    let tokens = encode(conditioned.as_deref().unwrap_or(&req.input))?
        .get_ids()
        .to_vec();
    if tokens.is_empty() {
        return Err(Error::admission(
            AdmissionError::Invalid,
            "input produced zero tokens",
        ));
    }

    let max_new_tokens = match req.max_tokens {
        Some(0) => {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "max_tokens must be at least 1",
            ));
        }
        Some(limit) => limit,
        None => {
            let per_input = speech.map_or(0, |s| s.default_max_tokens_per_input_token);
            // Conditioning consumes context but is not spoken.
            let input_tokens = if per_input != 0 && conditioned.is_some() {
                encode(&req.input)?.len()
            } else {
                tokens.len()
            };
            default_speech_max_tokens(
                runtime.config().limits.max_sequence_tokens,
                tokens.len(),
                input_tokens,
                per_input,
                speech.map_or(0, |s| s.default_max_tokens_offset),
            )
        }
    };

    drop(conditioned);
    drop(req.input);
    let prompt = Prompt {
        tokens,
        message_boundaries: Vec::new(),
        data: PromptData {
            language_index,
            audio_reference,
            ..PromptData::default()
        },
        conditioned_inputs: Vec::new(),
        conditioning: Vec::new(),
        sampling,
        core_parameters,
        max_new_tokens,
        reasoning_cut: None,
        stop_sequences: Vec::new(),
        stop_strings: Vec::new(),
        grammar: None,
        tml_guard: None,
        ignore_eos: false,
        cache_salt: None,
        cache_write_policy,
        logprobs: false,
        logprob_token_ids: Vec::new(),
        prompt_logprobs: false,
        prefill_only: false,
        preserve_message_anchor: false,
        defer_uneconomical_anchor: false,
        handoff_put: None,
        prefix_handoff: None,
        prederived_cache_salt: None,
    };

    let mut generation = runtime.generate(prompt)?;

    let mut headers = HeaderMap::new();
    headers.insert(
        "x-audio-sample-rate",
        audio_variant.sample_rate.to_string().parse().unwrap(),
    );
    headers.insert(
        "x-audio-channels",
        audio_variant.channels.to_string().parse().unwrap(),
    );

    if !streaming {
        let _ingress = ingress;
        let expected_sr = audio_variant.sample_rate;
        let expected_ch = audio_variant.channels;
        let expected_ch_usize = usize::from(expected_ch);
        let mut channels_planar: Vec<Vec<f32>> = vec![Vec::new(); expected_ch_usize];
        let mut finished = false;
        while let Some(event) = generation.events.recv().await {
            match event {
                GenerationEvent::AudioChunk {
                    sample_rate,
                    channels,
                    planar,
                } => {
                    if sample_rate != expected_sr
                        || channels != expected_ch
                        || expected_ch_usize == 0
                        || !planar.len().is_multiple_of(expected_ch_usize)
                    {
                        return Err(Error::execution(
                            ExecutionError::Completion,
                            "audio chunk geometry changed mid-stream",
                        ));
                    }
                    let n = planar.len() / expected_ch_usize;
                    for (ch, channel_buf) in channels_planar.iter_mut().enumerate() {
                        channel_buf.extend_from_slice(&planar[ch * n..(ch + 1) * n]);
                    }
                }
                GenerationEvent::Finished { .. } => {
                    finished = true;
                    generation.complete_output();
                    break;
                }
                GenerationEvent::AdmissionRejected(e) | GenerationEvent::Error(e) => {
                    return Err(e);
                }
                _ => {}
            }
        }
        if !finished {
            return Err(Error::execution(
                ExecutionError::Completion,
                "audio generation stream ended unexpectedly before completion",
            ));
        }
        let mut combined = Vec::new();
        for ch in &channels_planar {
            combined.extend_from_slice(ch);
        }
        let encoded = encode_buffered_audio(format, expected_sr, expected_ch, &combined)?;
        headers.insert(header::CONTENT_TYPE, format.content_type().parse().unwrap());
        headers.insert(
            header::CONTENT_LENGTH,
            encoded.len().to_string().parse().unwrap(),
        );
        return Ok((StatusCode::OK, headers, encoded).into_response());
    }

    let expected_sr = audio_variant.sample_rate;
    let expected_ch = audio_variant.channels;
    let mut flac_enc = if format == AudioResponseFormat::Flac {
        Some(
            tinymp4::FlacStreamEncoder::new(expected_sr, expected_ch)
                .map_err(|e| Error::from(format!("FLAC init failed: {e}")))?,
        )
    } else {
        None
    };
    let initial_header = match format {
        AudioResponseFormat::Wav => Some(
            tinymp4::encode_wav_header(expected_sr, expected_ch, None)
                .map_err(|e| Error::from(format!("WAV header encode failed: {e}")))?
                .to_vec(),
        ),
        AudioResponseFormat::Flac => Some(
            flac_enc
                .as_ref()
                .expect("FLAC encoder initialized")
                .header()
                .map_err(|e| Error::from(format!("FLAC header encode failed: {e}")))?,
        ),
        AudioResponseFormat::Pcm => None,
    };

    if stream_format == StreamFormat::Sse {
        headers.insert(header::CONTENT_TYPE, "text/event-stream".parse().unwrap());
        headers.insert(header::CACHE_CONTROL, "no-cache".parse().unwrap());
        let stream_state = state.clone();
        let stream = async_stream::stream! {
            let _ingress = ingress;
            let mut pending_header = initial_header;
            let mut terminal = false;
            while let Some(event) = generation.events.recv().await {
                match event {
                    GenerationEvent::AudioChunk { sample_rate, channels, planar } => {
                        if sample_rate != expected_sr
                            || channels != expected_ch
                            || channels == 0
                            || !planar.len().is_multiple_of(usize::from(channels))
                        {
                            let payload = json!({
                                "type": "error",
                                "error": { "message": "audio chunk geometry changed mid-stream" }
                            });
                            yield Ok::<_, std::io::Error>(format!("event: error\ndata: {payload}\n\n"));
                            terminal = true;
                            break;
                        }
                        let mut bytes = pending_header.take().unwrap_or_default();
                        let encoded = match format {
                            AudioResponseFormat::Wav | AudioResponseFormat::Pcm => {
                                tinymp4::encode_pcm_s16le(sample_rate, channels, &planar)
                                    .map_err(|e| format!("PCM encode failed: {e}"))
                            }
                            AudioResponseFormat::Flac => flac_enc
                                .as_mut()
                                .expect("FLAC encoder initialized")
                                .push_chunk(&planar)
                                .map_err(|e| format!("FLAC encode failed: {e}")),
                        };
                        match encoded {
                            Ok(chunk_bytes) => {
                                bytes.extend_from_slice(&chunk_bytes);
                                if !bytes.is_empty() {
                                    let b64 = base64::engine::general_purpose::STANDARD.encode(&bytes);
                                    let payload = json!({
                                        "type": "speech.audio.delta",
                                        "audio": b64,
                                    });
                                    yield Ok::<_, std::io::Error>(format!("event: speech.audio.delta\ndata: {payload}\n\n"));
                                }
                            }
                            Err(msg) => {
                                let payload = json!({
                                    "type": "error",
                                    "error": { "message": msg }
                                });
                                yield Ok::<_, std::io::Error>(format!("event: error\ndata: {payload}\n\n"));
                                terminal = true;
                                break;
                            }
                        }
                    }
                    GenerationEvent::Finished { prompt_tokens, generated_tokens, .. } => {
                        terminal = true;
                        generation.complete_output();
                        let payload = json!({
                            "type": "speech.audio.done",
                            "usage": {
                                "input_tokens": prompt_tokens,
                                "output_tokens": generated_tokens,
                                "total_tokens": prompt_tokens + generated_tokens as usize,
                            }
                        });
                        yield Ok::<_, std::io::Error>(format!("event: speech.audio.done\ndata: {payload}\n\n"));
                        break;
                    }
                    GenerationEvent::AdmissionRejected(e) | GenerationEvent::Error(e) => {
                        terminal = true;
                        let payload = json!({
                            "type": "error",
                            "error": { "message": e.to_string() }
                        });
                        yield Ok::<_, std::io::Error>(format!("event: error\ndata: {payload}\n\n"));
                        break;
                    }
                    _ => {}
                }
            }
            if !terminal {
                let payload = json!({
                    "type": "error",
                    "error": { "message": "audio generation stream ended unexpectedly" }
                });
                yield Ok::<_, std::io::Error>(format!("event: error\ndata: {payload}\n\n"));
            }
            stream_state.touch_activity();
        };
        return Ok((StatusCode::OK, headers, Body::from_stream(stream)).into_response());
    }

    // Raw chunked binary audio stream (`stream: true`, `stream_format: "audio"`).
    headers.insert(header::CONTENT_TYPE, format.content_type().parse().unwrap());
    let stream_state = state.clone();
    let stream = async_stream::stream! {
        let _ingress = ingress;
        if let Some(header_bytes) = initial_header {
            yield Ok::<_, std::io::Error>(header_bytes);
        }
        let mut finished = false;
        while let Some(event) = generation.events.recv().await {
            match event {
                GenerationEvent::AudioChunk { sample_rate, channels, planar } => {
                    if sample_rate != expected_sr
                        || channels != expected_ch
                        || channels == 0
                        || !planar.len().is_multiple_of(usize::from(channels))
                    {
                        yield Err(std::io::Error::other("audio chunk geometry changed mid-stream"));
                        finished = true;
                        break;
                    }
                    let encoded = match format {
                        AudioResponseFormat::Wav | AudioResponseFormat::Pcm => {
                            tinymp4::encode_pcm_s16le(sample_rate, channels, &planar)
                                .map_err(|e| std::io::Error::other(format!("PCM encode failed: {e}")))
                        }
                        AudioResponseFormat::Flac => flac_enc
                            .as_mut()
                            .expect("FLAC encoder initialized")
                            .push_chunk(&planar)
                            .map_err(|e| std::io::Error::other(format!("FLAC encode failed: {e}"))),
                    };
                    match encoded {
                        Ok(bytes) => {
                            if !bytes.is_empty() {
                                yield Ok::<_, std::io::Error>(bytes);
                            }
                        }
                        Err(err) => {
                            yield Err(err);
                            finished = true;
                            break;
                        }
                    }
                }
                GenerationEvent::Finished { .. } => {
                    finished = true;
                    generation.complete_output();
                    break;
                }
                GenerationEvent::AdmissionRejected(e) | GenerationEvent::Error(e) => {
                    yield Err(std::io::Error::other(e.to_string()));
                    finished = true;
                    break;
                }
                _ => {}
            }
        }
        if !finished {
            yield Err(std::io::Error::other("audio generation stream ended unexpectedly"));
        }
        stream_state.touch_activity();
    };
    Ok((StatusCode::OK, headers, Body::from_stream(stream)).into_response())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TranscriptionTask {
    Transcribe,
    Translate,
}

impl TranscriptionTask {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Transcribe => "transcribe",
            Self::Translate => "translate",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TranscriptionResponseFormat {
    Json,
    Text,
    VerboseJson,
    Srt,
    Vtt,
    DiarizedJson,
}

impl TranscriptionResponseFormat {
    fn parse(raw: Option<&str>) -> Result<Self> {
        match raw.map(str::trim).filter(|s| !s.is_empty()) {
            None | Some("json") => Ok(Self::Json),
            Some("text") => Ok(Self::Text),
            Some("verbose_json") => Ok(Self::VerboseJson),
            Some("srt") => Ok(Self::Srt),
            Some("vtt") => Ok(Self::Vtt),
            Some("diarized_json") => Ok(Self::DiarizedJson),
            Some(other) => Err(Error::admission(
                AdmissionError::Invalid,
                format!(
                    "unsupported response_format {other:?}; expected json, text, verbose_json, srt, vtt, or diarized_json"
                ),
            )),
        }
    }

    fn requests_timestamps(self) -> bool {
        matches!(
            self,
            Self::VerboseJson | Self::Srt | Self::Vtt | Self::DiarizedJson
        )
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct TimestampGranularities {
    explicit: bool,
    segment: bool,
    word: bool,
}

impl TimestampGranularities {
    fn push_raw(&mut self, raw: &str) -> Result<()> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Ok(());
        }
        if trimmed.starts_with('[') {
            let items: Vec<String> = serde_json::from_str(trimmed).map_err(|e| {
                Error::admission(
                    AdmissionError::Invalid,
                    format!("invalid timestamp_granularities JSON array: {e}"),
                )
            })?;
            for item in items {
                self.push_token(&item)?;
            }
        } else {
            for item in trimmed.split(',') {
                let token = item.trim();
                if !token.is_empty() {
                    self.push_token(token)?;
                }
            }
        }
        Ok(())
    }

    fn push_token(&mut self, token: &str) -> Result<()> {
        let clean = token.trim();
        if clean.eq_ignore_ascii_case("segment") {
            self.explicit = true;
            self.segment = true;
            Ok(())
        } else if clean.eq_ignore_ascii_case("word") {
            self.explicit = true;
            self.word = true;
            Ok(())
        } else {
            Err(Error::admission(
                AdmissionError::Invalid,
                format!(
                    "unsupported timestamp_granularities value {clean:?}; expected \"segment\" or \"word\""
                ),
            ))
        }
    }
}

/// Maximum number of `audio_input.max_samples` windows processed sequentially for a single
/// long-form `/v1/audio/transcriptions` or `/v1/audio/translations` upload (`128 * 30 s = 64 min`).
const MAX_LONG_FORM_AUDIO_CHUNKS: usize = 128;
/// Hard ceiling on total resampled planar F32 samples across all channels (`256 MiB`).
const MAX_TRANSCRIPTION_PLANAR_SAMPLES: usize = 64 * 1024 * 1024;

#[derive(Clone, Debug)]
struct PreparedAudioChunk {
    audio: PreparedAudioInput,
    offset_s: f64,
    duration_s: f64,
}

fn require_audio_transcription(
    state: &HttpState,
    task: TranscriptionTask,
) -> Result<(&Arc<ModelRuntime>, TranscriptionCapabilities, &TranscriptionFrontendContract)> {
    let Some(cap) = state.capabilities.transcription else {
        return Err(Error::admission(
            AdmissionError::Feature,
            "audio transcription is not supported by this model core",
        ));
    };
    if task == TranscriptionTask::Transcribe && !cap.has_transcription {
        return Err(Error::admission(
            AdmissionError::Feature,
            "audio transcription is not supported by this model core",
        ));
    }
    if task == TranscriptionTask::Translate && !cap.has_translation {
        return Err(Error::admission(
            AdmissionError::Feature,
            "audio translation is not supported by this model core",
        ));
    }
    match &state.runtime {
        ServingRuntime::Text { model, .. } => {
            let Some(tf) = model.config().contract.frontend.transcription.as_ref() else {
                return Err(Error::admission(
                    AdmissionError::Feature,
                    "audio transcription is not supported by this model core",
                ));
            };
            Ok((model, cap, tf))
        }
        ServingRuntime::Diffusion(_) | ServingRuntime::Encode(_) => Err(Error::admission(
            AdmissionError::Feature,
            "audio transcription is not supported by this model core",
        )),
    }
}

#[cfg(test)]
fn prepare_transcription_audio(
    audio_input: &AudioInputCapabilities,
    wav_bytes: axum::body::Bytes,
) -> Result<PreparedAudioInput> {
    prepare_audio_wav_slice(audio_input, &wav_bytes)
}

fn prepare_transcription_audio_chunks(
    audio_input: &AudioInputCapabilities,
    wav_bytes: &[u8],
) -> Result<(f64, Vec<PreparedAudioChunk>)> {
    let decoded = tinymp4::decode_wav(wav_bytes).map_err(|e| {
        Error::admission(
            AdmissionError::Invalid,
            format!("invalid WAV audio: {e}"),
        )
    })?;
    let ch_usize = usize::from(decoded.channels);
    if ch_usize == 0 || decoded.sample_rate == 0 || !decoded.planar.len().is_multiple_of(ch_usize) {
        return Err(Error::admission(
            AdmissionError::Invalid,
            "invalid audio PCM geometry",
        ));
    }
    let out_ch = usize::from(audio_input.channels);
    let chunk_cap = audio_input.max_samples;
    if out_ch == 0 || audio_input.sample_rate == 0 || chunk_cap < 16 {
        return Err(Error::admission(
            AdmissionError::Invalid,
            "invalid prepared audio_input geometry",
        ));
    }
    let in_samples = decoded.planar.len() / ch_usize;
    let max_total_samples = chunk_cap
        .saturating_mul(MAX_LONG_FORM_AUDIO_CHUNKS)
        .min(MAX_TRANSCRIPTION_PLANAR_SAMPLES / out_ch)
        .max(chunk_cap);
    let max_total_secs = max_total_samples as f64 / audio_input.sample_rate as f64;
    let resampled = if decoded.channels == audio_input.channels
        && decoded.sample_rate == audio_input.sample_rate
    {
        if in_samples < 16 {
            return Err(Error::admission(
                AdmissionError::Invalid,
                format!("audio too short ({in_samples} samples; minimum 16)"),
            ));
        }
        if in_samples > max_total_samples {
            return Err(Error::admission(
                AdmissionError::Invalid,
                format!("audio exceeds maximum supported duration of {max_total_secs:.1}s"),
            ));
        }
        decoded.planar
    } else {
        if in_samples == 0 {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "audio too short (0 samples; minimum 16)",
            ));
        }
        if (in_samples as u128).saturating_mul(u128::from(audio_input.sample_rate))
            > (max_total_samples as u128)
                .saturating_add(2)
                .saturating_mul(u128::from(decoded.sample_rate))
        {
            return Err(Error::admission(
                AdmissionError::Invalid,
                format!("audio exceeds maximum supported duration of {max_total_secs:.1}s"),
            ));
        }
        let resampled = tinymp4::resample_planar_f32(
            &decoded.planar,
            decoded.channels,
            decoded.sample_rate,
            audio_input.channels,
            audio_input.sample_rate,
        )
        .map_err(|e| {
            Error::admission(
                AdmissionError::Invalid,
                format!("failed to resample audio: {e}"),
            )
        })?;
        drop(decoded);
        resampled
    };
    if !resampled.len().is_multiple_of(out_ch) {
        return Err(Error::admission(
            AdmissionError::Invalid,
            "invalid resampled audio PCM geometry",
        ));
    }
    let total_samples = resampled.len() / out_ch;
    if total_samples < 16 {
        return Err(Error::admission(
            AdmissionError::Invalid,
            format!("audio too short ({total_samples} samples; minimum 16)"),
        ));
    }
    if total_samples > max_total_samples {
        return Err(Error::admission(
            AdmissionError::Invalid,
            format!("audio exceeds maximum supported duration of {max_total_secs:.1}s"),
        ));
    }
    let sr_f64 = audio_input.sample_rate as f64;
    let total_duration_s = total_samples as f64 / sr_f64;
    if total_samples <= chunk_cap {
        return Ok((
            total_duration_s,
            vec![PreparedAudioChunk {
                audio: PreparedAudioInput {
                    sample_rate: audio_input.sample_rate,
                    channels: audio_input.channels,
                    samples_per_channel: total_samples,
                    planar: resampled,
                },
                offset_s: 0.0,
                duration_s: total_duration_s,
            }],
        ));
    }
    let num_chunks = total_samples.div_ceil(chunk_cap);
    let mut chunks = Vec::with_capacity(num_chunks);
    let mut start = 0usize;
    while start < total_samples {
        let raw_len = (total_samples - start).min(chunk_cap);
        let padded_len = raw_len.max(16);
        let mut chunk_planar = Vec::with_capacity(out_ch * padded_len);
        for ch in 0..out_ch {
            let ch_base = ch * total_samples;
            chunk_planar.extend_from_slice(&resampled[ch_base + start..ch_base + start + raw_len]);
            if padded_len > raw_len {
                chunk_planar.resize(chunk_planar.len() + (padded_len - raw_len), 0.0);
            }
        }
        chunks.push(PreparedAudioChunk {
            audio: PreparedAudioInput {
                sample_rate: audio_input.sample_rate,
                channels: audio_input.channels,
                samples_per_channel: padded_len,
                planar: chunk_planar,
            },
            offset_s: start as f64 / sr_f64,
            duration_s: raw_len as f64 / sr_f64,
        });
        start += raw_len;
    }
    Ok((total_duration_s, chunks))
}

pub(super) fn prepare_audio_wav_slice(
    audio_input: &AudioInputCapabilities,
    wav_bytes: &[u8],
) -> Result<PreparedAudioInput> {
    let decoded = tinymp4::decode_wav(wav_bytes).map_err(|e| {
        Error::admission(
            AdmissionError::Invalid,
            format!("invalid WAV audio: {e}"),
        )
    })?;
    let ch_usize = usize::from(decoded.channels);
    if ch_usize == 0 || decoded.sample_rate == 0 || !decoded.planar.len().is_multiple_of(ch_usize) {
        return Err(Error::admission(
            AdmissionError::Invalid,
            "invalid audio PCM geometry",
        ));
    }
    let in_samples = decoded.planar.len() / ch_usize;
    let max_samples = audio_input.max_samples;
    let max_secs = max_samples as f64 / audio_input.sample_rate.max(1) as f64;
    let resampled = if decoded.channels == audio_input.channels
        && decoded.sample_rate == audio_input.sample_rate
    {
        if in_samples < 16 {
            return Err(Error::admission(
                AdmissionError::Invalid,
                format!("audio too short ({in_samples} samples; minimum 16)"),
            ));
        }
        if in_samples > max_samples {
            return Err(Error::admission(
                AdmissionError::Invalid,
                format!("audio exceeds maximum supported duration of {max_secs:.1}s"),
            ));
        }
        decoded.planar
    } else {
        if in_samples == 0 {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "audio too short (0 samples; minimum 16)",
            ));
        }
        if (in_samples as u128).saturating_mul(u128::from(audio_input.sample_rate))
            > (max_samples as u128)
                .saturating_add(2)
                .saturating_mul(u128::from(decoded.sample_rate))
        {
            return Err(Error::admission(
                AdmissionError::Invalid,
                format!("audio exceeds maximum supported duration of {max_secs:.1}s"),
            ));
        }
        let resampled = tinymp4::resample_planar_f32(
            &decoded.planar,
            decoded.channels,
            decoded.sample_rate,
            audio_input.channels,
            audio_input.sample_rate,
        )
        .map_err(|e| {
            Error::admission(
                AdmissionError::Invalid,
                format!("failed to resample audio: {e}"),
            )
        })?;
        drop(decoded);
        resampled
    };
    let out_ch = usize::from(audio_input.channels);
    if out_ch == 0 || audio_input.sample_rate == 0 || !resampled.len().is_multiple_of(out_ch) {
        return Err(Error::admission(
            AdmissionError::Invalid,
            "invalid resampled audio PCM geometry",
        ));
    }
    let samples_per_channel = resampled.len() / out_ch;
    if samples_per_channel < 16 {
        return Err(Error::admission(
            AdmissionError::Invalid,
            format!("audio too short ({samples_per_channel} samples; minimum 16)"),
        ));
    }
    if samples_per_channel > max_samples {
        return Err(Error::admission(
            AdmissionError::Invalid,
            format!("audio exceeds maximum supported duration of {max_secs:.1}s"),
        ));
    }
    Ok(PreparedAudioInput {
        sample_rate: audio_input.sample_rate,
        channels: audio_input.channels,
        samples_per_channel,
        planar: resampled,
    })
}

fn resolve_transcription_language(
    tf: &TranscriptionFrontendContract,
    binds_language_index: bool,
    raw_language: Option<&str>,
) -> Result<(Option<String>, Option<i32>)> {
    if binds_language_index && tf.languages.is_empty() {
        return Err(Error::admission(
            AdmissionError::Invalid,
            "language_index requires a non-empty transcription language table",
        ));
    }
    let cleaned = raw_language.map(str::trim).filter(|s| {
        !s.is_empty()
            && !s.eq_ignore_ascii_case("auto")
            && !s.eq_ignore_ascii_case("null")
            && !s.eq_ignore_ascii_case("none")
    });
    let target = match cleaned {
        Some(lang) => {
            if lang.len() > 32
                || !lang
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b' '))
            {
                return Err(Error::admission(
                    AdmissionError::Invalid,
                    format!("invalid language {lang:?}"),
                ));
            }
            Some((lang, "unsupported language"))
        }
        None if !tf.default_language.is_empty() => {
            Some((tf.default_language.as_str(), "unsupported default language"))
        }
        None if binds_language_index => {
            if tf.languages.len() == 1 {
                return Ok((Some(tf.languages[0].clone()), Some(0)));
            }
            return Err(Error::admission(
                AdmissionError::Invalid,
                "language is required by this model core",
            ));
        }
        None => None,
    };
    let Some((lang, err_prefix)) = target else {
        return Ok((None, None));
    };
    if !tf.languages.is_empty() {
        let idx = tf
            .languages
            .iter()
            .position(|candidate| candidate.eq_ignore_ascii_case(lang))
            .ok_or_else(|| {
                Error::admission(AdmissionError::Invalid, format!("{err_prefix} {lang:?}"))
            })?;
        let lang_idx = binds_language_index.then_some(idx as i32);
        Ok((Some(tf.languages[idx].clone()), lang_idx))
    } else {
        Ok((Some(lang.to_owned()), None))
    }
}

fn default_transcription_max_tokens(
    max_sequence_tokens: usize,
    prompt_tokens: usize,
    duration_s: f64,
    per_second: u32,
    offset: u32,
) -> u32 {
    let remaining = max_sequence_tokens.saturating_sub(prompt_tokens).clamp(1, 4096);
    if per_second == 0 && offset == 0 {
        return remaining as u32;
    }
    let scaled = (duration_s * f64::from(per_second)).ceil().max(0.0) as usize;
    scaled.saturating_add(offset as usize).clamp(1, remaining) as u32
}

/// Trims leading and trailing whitespace incrementally for SSE transcription deltas so
/// `concat(deltas) == transcript.text.done.text == buffered.text`.
#[derive(Default)]
struct SseTranscriptionFormatter {
    full_text: String,
    emitted: bool,
    pending_ws: String,
}

impl SseTranscriptionFormatter {
    fn push_delta(&mut self, delta: &str) -> Option<&str> {
        let text = if !self.emitted {
            delta.trim_start()
        } else {
            delta
        };
        if text.is_empty() {
            return None;
        }
        let core = text.trim_end();
        let trailing_ws = &text[core.len()..];
        if core.is_empty() {
            if self.emitted {
                self.pending_ws.push_str(trailing_ws);
            }
            return None;
        }
        let start = self.full_text.len();
        if self.emitted && !self.pending_ws.is_empty() {
            self.full_text.push_str(&self.pending_ws);
            self.pending_ws.clear();
        }
        self.full_text.push_str(core);
        self.pending_ws.push_str(trailing_ws);
        self.emitted = true;
        Some(&self.full_text[start..])
    }

    fn finish(&mut self, tail: &str) -> Option<&str> {
        let start = self.full_text.len();
        let emitted = self.push_delta(tail).is_some();
        self.pending_ws.clear();
        emitted.then(|| &self.full_text[start..])
    }

    fn full_text(&self) -> &str {
        self.full_text.as_str()
    }
}

#[allow(clippy::too_many_arguments)]
fn build_transcription_prompt(
    state: &HttpState,
    runtime: &ModelRuntime,
    audio: PreparedAudioInput,
    task: TranscriptionTask,
    language: Option<&str>,
    language_index: Option<i32>,
    prompt_text: Option<&str>,
    timestamps: bool,
    sampling: SamplingParameters,
    cache_write_policy: crate::cache::PrefixCacheWritePolicy,
) -> Result<Prompt> {
    build_transcription_prompt_for_config_with_timestamps(
        &state.frontend,
        runtime.config(),
        audio,
        task,
        language,
        language_index,
        prompt_text,
        timestamps,
        sampling,
        cache_write_policy,
    )
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
fn build_transcription_prompt_for_config(
    frontend: &crate::frontend::Frontend,
    config: &crate::model::ModelConfig,
    audio: PreparedAudioInput,
    task: TranscriptionTask,
    language: Option<&str>,
    language_index: Option<i32>,
    prompt_text: Option<&str>,
    sampling: SamplingParameters,
    cache_write_policy: crate::cache::PrefixCacheWritePolicy,
) -> Result<Prompt> {
    build_transcription_prompt_for_config_with_timestamps(
        frontend,
        config,
        audio,
        task,
        language,
        language_index,
        prompt_text,
        false,
        sampling,
        cache_write_policy,
    )
}

#[allow(clippy::too_many_arguments)]
fn build_transcription_prompt_for_config_with_timestamps(
    frontend: &crate::frontend::Frontend,
    config: &crate::model::ModelConfig,
    audio: PreparedAudioInput,
    task: TranscriptionTask,
    language: Option<&str>,
    language_index: Option<i32>,
    prompt_text: Option<&str>,
    timestamps: bool,
    sampling: SamplingParameters,
    cache_write_policy: crate::cache::PrefixCacheWritePolicy,
) -> Result<Prompt> {
    let Some(tf) = config.contract.frontend.transcription.as_ref() else {
        return Err(Error::admission(
            AdmissionError::Feature,
            "audio transcription is not supported by this model core",
        ));
    };
    let duration_ms = ((audio.samples_per_channel as u128)
        .saturating_mul(1000)
        / u128::from(audio.sample_rate.max(1))) as u64;
    let duration_s = audio.samples_per_channel as f64 / audio.sample_rate.max(1) as f64;

    let mut ctx = serde_json::Map::new();
    ctx.insert("audio_samples".into(), json!(audio.samples_per_channel));
    ctx.insert("sample_rate".into(), json!(audio.sample_rate));
    ctx.insert("audio_channels".into(), json!(audio.channels));
    ctx.insert("audio_duration_ms".into(), json!(duration_ms));
    ctx.insert("task".into(), json!(task.as_str()));
    ctx.insert("timestamps".into(), json!(timestamps));
    ctx.insert(
        "language".into(),
        match language {
            Some(l) => json!(l),
            None => serde_json::Value::Null,
        },
    );
    ctx.insert(
        "prompt".into(),
        match prompt_text {
            Some(p) => json!(p),
            None => serde_json::Value::Null,
        },
    );

    // `prompt` is always omitted from control_keys so untrusted request text is encoded with
    // the ordinary tokenizer and cannot inject control tokens. `language` is trusted as a
    // control key only when constrained by `tf.languages` (or when it matches the core's
    // `tf.default_language` or is absent), preventing free-form caller `language` values from
    // synthesizing special tokens in templates like `<|{{ language }}|>`.
    const CONTROL_KEYS_WITH_LANGUAGE: &[&str] = &[
        "audio_samples",
        "sample_rate",
        "audio_channels",
        "audio_duration_ms",
        "task",
        "timestamps",
        "language",
    ];
    const CONTROL_KEYS_WITHOUT_LANGUAGE: &[&str] = &[
        "audio_samples",
        "sample_rate",
        "audio_channels",
        "audio_duration_ms",
        "task",
        "timestamps",
    ];
    let language_trusted = !tf.languages.is_empty()
        || language.is_none()
        || (!tf.default_language.is_empty() && language == Some(tf.default_language.as_str()));
    let control_keys = if language_trusted {
        CONTROL_KEYS_WITH_LANGUAGE
    } else {
        CONTROL_KEYS_WITHOUT_LANGUAGE
    };
    let tokens = frontend.render_transcription_prompt(
        task == TranscriptionTask::Translate,
        &ctx,
        control_keys,
    )?;
    if tokens.is_empty() {
        return Err(Error::admission(
            AdmissionError::Invalid,
            "transcription prompt template produced zero tokens",
        ));
    }
    let contract = &config.contract;
    if tokens
        .iter()
        .any(|&token| (token as usize) >= contract.input_vocabulary)
    {
        return Err(Error::admission(
            AdmissionError::Invalid,
            "transcription prompt contains a token id outside input_vocabulary",
        ));
    }
    if tokens
        .iter()
        .any(|token| contract.frontend.rejected_tokens.contains(token))
    {
        return Err(Error::admission(
            AdmissionError::Invalid,
            "transcription prompt contains a token rejected by the prepared frontend contract",
        ));
    }
    let max_seq = config.limits.max_sequence_tokens;
    if tokens.len() >= max_seq {
        return Err(Error::admission(
            AdmissionError::Context,
            format!(
                "transcription prompt ({} tokens) reaches or exceeds max_sequence_tokens ({max_seq})",
                tokens.len()
            ),
        ));
    }
    let positions = if contract.frontend.position_dimensions == 3 {
        (0..tokens.len()).map(|p| [p as i64; 3]).collect()
    } else {
        Vec::new()
    };
    let vision_token_indices = if let Some(layout) = contract.frontend.image_tokens.as_ref() {
        if tokens.iter().any(|&token| layout.is_feature_token(token)) {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "transcription prompt contains an image or video feature token without vision inputs",
            ));
        }
        if let Some(span) = layout.span.as_ref()
            && tokens.iter().any(|token| {
                let scoped = *token == span.start_token
                    || *token == span.end_token
                    || span.interior_tokens.contains(token);
                scoped && !span.unscoped_tokens.contains(token)
            })
        {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "transcription prompt contains a scoped image span token without image inputs",
            ));
        }
        vec![-1; tokens.len()]
    } else {
        Vec::new()
    };
    let core_parameters = contract.resolve_core_parameters(&CoreParameters::default())?;
    let max_new_tokens = default_transcription_max_tokens(
        max_seq,
        tokens.len(),
        duration_s,
        tf.default_max_tokens_per_second,
        tf.default_max_tokens_offset,
    );
    Ok(Prompt {
        tokens,
        message_boundaries: Vec::new(),
        data: PromptData {
            positions,
            vision_token_indices,
            language_index,
            audio_reference: Some(audio),
            ..PromptData::default()
        },
        conditioned_inputs: Vec::new(),
        conditioning: Vec::new(),
        sampling,
        core_parameters,
        max_new_tokens,
        reasoning_cut: None,
        stop_sequences: Vec::new(),
        stop_strings: Vec::new(),
        grammar: None,
        tml_guard: None,
        ignore_eos: false,
        cache_salt: None,
        cache_write_policy,
        logprobs: false,
        logprob_token_ids: Vec::new(),
        prompt_logprobs: false,
        preserve_message_anchor: false,
        defer_uneconomical_anchor: false,
        prefill_only: false,
        handoff_put: None,
        prefix_handoff: None,
        prederived_cache_salt: None,
    })
}

/// `POST /v1/audio/transcriptions`
pub(super) async fn create_transcription(
    State(state): State<Arc<HttpState>>,
    Extension(model_catalog): Extension<Arc<super::models::ModelCatalog>>,
    Extension(ingress): Extension<Arc<tokio::sync::OwnedSemaphorePermit>>,
    request: Request,
) -> Response {
    match handle_audio_text_with_timeout(
        state,
        &model_catalog,
        ingress,
        request,
        TranscriptionTask::Transcribe,
        BODY_READ_TIMEOUT,
    )
    .await
    {
        Ok(response) => response,
        Err(error) => error_response(&error),
    }
}

/// `POST /v1/audio/translations`
pub(super) async fn create_translation(
    State(state): State<Arc<HttpState>>,
    Extension(model_catalog): Extension<Arc<super::models::ModelCatalog>>,
    Extension(ingress): Extension<Arc<tokio::sync::OwnedSemaphorePermit>>,
    request: Request,
) -> Response {
    match handle_audio_text_with_timeout(
        state,
        &model_catalog,
        ingress,
        request,
        TranscriptionTask::Translate,
        BODY_READ_TIMEOUT,
    )
    .await
    {
        Ok(response) => response,
        Err(error) => error_response(&error),
    }
}

async fn handle_audio_text_with_timeout(
    state: Arc<HttpState>,
    model_catalog: &super::models::ModelCatalog,
    ingress: Arc<tokio::sync::OwnedSemaphorePermit>,
    request: Request,
    task: TranscriptionTask,
    body_read_timeout: std::time::Duration,
) -> Result<Response> {
    let (runtime_ref, cap, tf_ref) = require_audio_transcription(&state, task)?;
    let runtime = runtime_ref.clone();
    let tf = tf_ref.clone();
    let audio_input = runtime.config().contract.audio_input.clone();
    let cache_write_policy = super::http::parse_cache_control_write_policy(request.headers());

    let mut multipart = Multipart::from_request(request, &state).await.map_err(|e| {
        Error::admission(
            AdmissionError::Invalid,
            format!("multipart/form-data is required: {e}"),
        )
    })?;

    let deadline = tokio::time::Instant::now() + body_read_timeout;
    let parsed_fields = tokio::time::timeout_at(deadline, async {
        let mut audio_bytes: Option<axum::body::Bytes> = None;
        let mut model: Option<String> = None;
        let mut language: Option<String> = None;
        let mut prompt_text: Option<String> = None;
        let mut response_format: Option<String> = None;
        let mut temperature: Option<f32> = None;
        let mut stream = false;
        let mut granularities = TimestampGranularities::default();
        let mut total_bytes: usize = 0;

        loop {
            let field = match multipart.next_field().await {
                Ok(Some(field)) => field,
                Ok(None) => break,
                Err(e) if e.status() == StatusCode::PAYLOAD_TOO_LARGE => {
                    return Ok(Err(super::http::error(
                        Protocol::Chat,
                        StatusCode::PAYLOAD_TOO_LARGE,
                        "request body exceeds maximum allowed size",
                    )));
                }
                Err(e) => {
                    return Err(Error::admission(
                        AdmissionError::Invalid,
                        format!("invalid multipart form data: {e}"),
                    ));
                }
            };
            let Some(field_name) = field.name().map(str::to_owned) else {
                return Err(Error::admission(
                    AdmissionError::Invalid,
                    "multipart field is missing a name",
                ));
            };
            let bytes = match field.bytes().await {
                Ok(bytes) => bytes,
                Err(e) if e.status() == StatusCode::PAYLOAD_TOO_LARGE => {
                    return Ok(Err(super::http::error(
                        Protocol::Chat,
                        StatusCode::PAYLOAD_TOO_LARGE,
                        "request body exceeds maximum allowed size",
                    )));
                }
                Err(e) => {
                    return Err(Error::admission(
                        AdmissionError::Invalid,
                        format!("failed reading multipart field {field_name:?}: {e}"),
                    ));
                }
            };
            total_bytes = total_bytes.saturating_add(bytes.len());
            if total_bytes > state.max_body_bytes {
                return Ok(Err(super::http::error(
                    Protocol::Chat,
                    StatusCode::PAYLOAD_TOO_LARGE,
                    "request body exceeds maximum allowed size",
                )));
            }
            match field_name.as_str() {
                "file" | "audio" => {
                    if audio_bytes.is_some() {
                        return Err(Error::admission(
                            AdmissionError::Invalid,
                            "only one audio file field is supported",
                        ));
                    }
                    audio_bytes = Some(bytes);
                }
                "model" => {
                    let text = std::str::from_utf8(&bytes).map_err(|e| {
                        Error::admission(AdmissionError::Invalid, format!("invalid model: {e}"))
                    })?;
                    model = Some(text.trim().to_owned());
                }
                "language" => {
                    let text = std::str::from_utf8(&bytes).map_err(|e| {
                        Error::admission(AdmissionError::Invalid, format!("invalid language: {e}"))
                    })?;
                    language = Some(text.trim().to_owned());
                }
                "prompt" => {
                    let text = std::str::from_utf8(&bytes).map_err(|e| {
                        Error::admission(AdmissionError::Invalid, format!("invalid prompt: {e}"))
                    })?;
                    let trimmed = text.trim();
                    prompt_text = if trimmed.is_empty() {
                        None
                    } else {
                        Some(trimmed.to_owned())
                    };
                }
                "response_format" => {
                    let text = std::str::from_utf8(&bytes).map_err(|e| {
                        Error::admission(
                            AdmissionError::Invalid,
                            format!("invalid response_format: {e}"),
                        )
                    })?;
                    response_format = Some(text.trim().to_owned());
                }
                "temperature" => {
                    let text = std::str::from_utf8(&bytes).map_err(|e| {
                        Error::admission(
                            AdmissionError::Invalid,
                            format!("invalid temperature: {e}"),
                        )
                    })?;
                    let trimmed = text.trim();
                    if !trimmed.is_empty() {
                        let parsed: f32 = trimmed.parse().map_err(|_| {
                            Error::admission(
                                AdmissionError::Invalid,
                                format!("invalid temperature {trimmed:?}"),
                            )
                        })?;
                        temperature = Some(parsed);
                    }
                }
                "stream" => {
                    let text = std::str::from_utf8(&bytes).map_err(|e| {
                        Error::admission(AdmissionError::Invalid, format!("invalid stream: {e}"))
                    })?;
                    let trimmed = text.trim();
                    if trimmed.eq_ignore_ascii_case("true") || trimmed == "1" {
                        stream = true;
                    } else if trimmed.eq_ignore_ascii_case("false")
                        || trimmed == "0"
                        || trimmed.is_empty()
                    {
                        stream = false;
                    } else {
                        return Err(Error::admission(
                            AdmissionError::Invalid,
                            format!("invalid stream boolean {trimmed:?}"),
                        ));
                    }
                }
                "timestamp_granularities" | "timestamp_granularities[]" => {
                    let text = std::str::from_utf8(&bytes).map_err(|e| {
                        Error::admission(
                            AdmissionError::Invalid,
                            format!("invalid timestamp_granularities: {e}"),
                        )
                    })?;
                    granularities.push_raw(text)?;
                }
                "chunking_strategy" => {
                    let text = std::str::from_utf8(&bytes).map_err(|e| {
                        Error::admission(
                            AdmissionError::Invalid,
                            format!("invalid chunking_strategy: {e}"),
                        )
                    })?;
                    if !text.trim().is_empty() {
                        return Err(Error::admission(
                            AdmissionError::Feature,
                            "chunking_strategy is not supported by this model core",
                        ));
                    }
                }
                other => {
                    return Err(Error::admission(
                        AdmissionError::Invalid,
                        format!("unknown multipart field {other:?}"),
                    ));
                }
            }
        }
        Ok(Ok((
            audio_bytes,
            model,
            language,
            prompt_text,
            response_format,
            temperature,
            stream,
            granularities,
        )))
    })
    .await;
    let (
        audio_bytes,
        model,
        language,
        prompt_text,
        response_format,
        temperature,
        stream,
        granularities,
    ) = match parsed_fields {
        Ok(Ok(Ok(fields))) => fields,
        Ok(Ok(Err(response))) => return Ok(response),
        Ok(Err(error)) => return Err(error),
        Err(_) => {
            return Ok(super::error(
                StatusCode::REQUEST_TIMEOUT,
                "request body read timed out",
            ));
        }
    };

    if let Some(m) = model.as_deref().filter(|s| !s.is_empty())
        && !model_catalog.accepts(m)
    {
        return Err(Error::admission(
            AdmissionError::Invalid,
            format!("unknown model {m:?}"),
        ));
    }
    let format = TranscriptionResponseFormat::parse(response_format.as_deref())?;
    if stream && format != TranscriptionResponseFormat::Json {
        return Err(Error::admission(
            AdmissionError::Invalid,
            "stream=true is only supported with response_format=\"json\"",
        ));
    }
    if granularities.explicit
        && !matches!(
            format,
            TranscriptionResponseFormat::VerboseJson | TranscriptionResponseFormat::DiarizedJson
        )
    {
        return Err(Error::admission(
            AdmissionError::Invalid,
            "timestamp_granularities requires response_format=\"verbose_json\" or \"diarized_json\"",
        ));
    }
    let (resolved_language, language_index) =
        resolve_transcription_language(&tf, cap.binds_language_index, language.as_deref())?;
    let Some(wav_bytes) = audio_bytes.filter(|b| !b.is_empty()) else {
        return Err(Error::admission(
            AdmissionError::Invalid,
            "audio file field is required",
        ));
    };

    let mut sampling_obj = serde_json::Map::new();
    if let Some(temp) = temperature {
        if !temp.is_finite() || temp < 0.0 {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "temperature must be a non-negative finite number",
            ));
        }
        sampling_obj.insert("temperature".into(), json!(temp));
    }
    let sampling = super::request::sampling_parameters(
        &sampling_obj,
        &runtime.config().sampling_defaults,
        &runtime.config().sampling_ranges,
    )?;

    let wants_timestamps = format.requests_timestamps();
    let frontend_permit = state
        .frontend_slots
        .clone()
        .acquire_owned()
        .await
        .map_err(|_| Error::admission(AdmissionError::Unavailable, "server shutting down"))?;
    let blocking_state = state.clone();
    let blocking_runtime = runtime.clone();
    let blocking_language = resolved_language.clone();
    let blocking_prompt_text = prompt_text.clone();
    let (duration_s, chunk_prompts) =
        tokio::task::spawn_blocking(move || -> Result<(f64, Vec<(f64, f64, Prompt)>)> {
            let _frontend_permit = frontend_permit;
            let (total_duration_s, chunks) =
                prepare_transcription_audio_chunks(&audio_input, &wav_bytes)?;
            let mut built = Vec::with_capacity(chunks.len());
            for chunk in chunks {
                let prompt = build_transcription_prompt(
                    &blocking_state,
                    &blocking_runtime,
                    chunk.audio,
                    task,
                    blocking_language.as_deref(),
                    language_index,
                    blocking_prompt_text.as_deref(),
                    wants_timestamps,
                    sampling.clone(),
                    cache_write_policy,
                )?;
                built.push((chunk.offset_s, chunk.duration_s, prompt));
            }
            Ok((total_duration_s, built))
        })
        .await
        .map_err(|e| Error::from(format!("audio decode failed: {e}")))??;

    if stream {
        let mut prompts_iter = chunk_prompts.into_iter().map(|(_, _, p)| p);
        let first_prompt = prompts_iter.next().ok_or_else(|| {
            Error::admission(AdmissionError::Invalid, "audio file produced zero chunks")
        })?;
        // Enqueue chunk 0 before returning HTTP 200 so capacity/admission errors map to proper
        // HTTP status codes, then run any subsequent long-form chunks sequentially in-stream.
        let first_generation = runtime.generate_for_output(vec![first_prompt], None)?.remove(0);

        let stream_state = state.clone();
        let stream_runtime = runtime.clone();
        let stream_ingress = ingress;
        let stream_languages = tf.languages.clone();
        let sse = async_stream::stream! {
            let _ingress = stream_ingress;
            let mut formatter = SseTranscriptionFormatter::default();
            let eos_ids = &stream_runtime.config().eos_token_ids;
            let mut current_gen = Some(first_generation);
            let mut chunk_index = 0usize;

            loop {
                let mut generation = match current_gen.take() {
                    Some(g) => g,
                    None => match prompts_iter.next() {
                        Some(next_prompt) => match stream_runtime.generate_for_output(vec![next_prompt], None) {
                            Ok(mut v) => v.remove(0),
                            Err(e) => {
                                let payload = json!({ "error": Protocol::Chat.failure(&e)["error"] });
                                yield Ok::<_, std::io::Error>(format!("event: error\ndata: {payload}\n\n"));
                                stream_state.touch_activity();
                                return;
                            }
                        },
                        None => break,
                    },
                };

                if chunk_index > 0
                    && !formatter.full_text().is_empty()
                    && let Some(piece) = formatter.push_delta(" ")
                {
                    let ev = json!({ "type": "transcript.text.delta", "delta": piece });
                    yield Ok(format!("event: transcript.text.delta\ndata: {ev}\n\n"));
                }
                chunk_index += 1;

                let mut decoder = stream_state.frontend.incremental_decoder(true);
                let mut failed = false;
                let mut finished = false;

                while let Some(event) = generation.events.recv().await {
                    let tok = match event {
                        GenerationEvent::Token(tok) => Some(tok),
                        GenerationEvent::LogprobToken(lp) => Some(lp.token),
                        GenerationEvent::Finished { .. } => {
                            finished = true;
                            break;
                        }
                        GenerationEvent::AdmissionRejected(e) | GenerationEvent::Error(e) => {
                            let payload = json!({ "error": Protocol::Chat.failure(&e)["error"] });
                            yield Ok(format!("event: error\ndata: {payload}\n\n"));
                            failed = true;
                            break;
                        }
                        _ => None,
                    };
                    if let Some(tok) = tok {
                        if eos_ids.contains(&tok)
                            || is_special_or_structured_audio_token(
                                &stream_state.frontend,
                                tok,
                                &stream_languages,
                            )
                        {
                            continue;
                        }
                        match decoder.push(&[tok]) {
                            Ok(Some(delta)) => {
                                let frame = formatter.push_delta(&delta).map(|piece| {
                                    let ev =
                                        json!({ "type": "transcript.text.delta", "delta": piece });
                                    format!("event: transcript.text.delta\ndata: {ev}\n\n")
                                });
                                if let Some(frame) = frame {
                                    yield Ok(frame);
                                }
                            }
                            Ok(None) => {}
                            Err(e) => {
                                generation.fail_output();
                                let payload = json!({ "error": Protocol::Chat.failure(&e)["error"] });
                                yield Ok(format!("event: error\ndata: {payload}\n\n"));
                                failed = true;
                                break;
                            }
                        }
                    }
                }
                if failed {
                    stream_state.touch_activity();
                    return;
                }
                if !finished {
                    generation.fail_output();
                    let e = Error::execution(
                        ExecutionError::Completion,
                        "transcription generation stream ended unexpectedly before completion",
                    );
                    let payload = json!({ "error": Protocol::Chat.failure(&e)["error"] });
                    yield Ok(format!("event: error\ndata: {payload}\n\n"));
                    stream_state.touch_activity();
                    return;
                }
                match decoder.finish() {
                    Ok(tail) => {
                        generation.complete_output();
                        let frame = formatter.finish(&tail).map(|piece| {
                            let ev = json!({ "type": "transcript.text.delta", "delta": piece });
                            format!("event: transcript.text.delta\ndata: {ev}\n\n")
                        });
                        if let Some(frame) = frame {
                            yield Ok(frame);
                        }
                    }
                    Err(e) => {
                        generation.fail_output();
                        let payload = json!({ "error": Protocol::Chat.failure(&e)["error"] });
                        yield Ok(format!("event: error\ndata: {payload}\n\n"));
                        stream_state.touch_activity();
                        return;
                    }
                }
            }
            stream_state.touch_activity();
            let done = json!({ "type": "transcript.text.done", "text": formatter.full_text() });
            yield Ok(format!("event: transcript.text.done\ndata: {done}\n\n"));
        };
        let mut headers = HeaderMap::new();
        headers.insert(
            header::CONTENT_TYPE,
            "text/event-stream; charset=utf-8".parse().unwrap(),
        );
        headers.insert(header::CACHE_CONTROL, "no-cache".parse().unwrap());
        return Ok((StatusCode::OK, headers, Body::from_stream(sse)).into_response());
    }

    let _ingress = ingress;
    let eos_ids = &runtime.config().eos_token_ids;
    let mut chunk_token_runs: Vec<(f64, f64, Vec<u32>)> = Vec::with_capacity(chunk_prompts.len());
    for (offset_s, chunk_dur_s, prompt) in chunk_prompts {
        let mut generation = runtime.generate_for_output(vec![prompt], None)?.remove(0);
        let mut generated_ids: Vec<u32> = Vec::new();
        let mut finished = false;
        while let Some(event) = generation.events.recv().await {
            match event {
                GenerationEvent::Token(tok) => {
                    if !eos_ids.contains(&tok) {
                        generated_ids.push(tok);
                    }
                }
                GenerationEvent::LogprobToken(lp) => {
                    if !eos_ids.contains(&lp.token) {
                        generated_ids.push(lp.token);
                    }
                }
                GenerationEvent::Finished { .. } => {
                    finished = true;
                    break;
                }
                GenerationEvent::AdmissionRejected(e) | GenerationEvent::Error(e) => {
                    return Err(e);
                }
                _ => {}
            }
        }
        if !finished {
            generation.fail_output();
            return Err(Error::execution(
                ExecutionError::Completion,
                "transcription generation stream ended unexpectedly before completion",
            ));
        }
        generation.complete_output();
        chunk_token_runs.push((offset_s, chunk_dur_s, generated_ids));
    }
    let parsed = parse_transcription_chunks(
        &state.frontend,
        &tf.languages,
        duration_s,
        &chunk_token_runs,
    )?;
    state.touch_activity();

    let response_language = resolved_language
        .or(parsed.detected_language.clone())
        .unwrap_or_else(|| "auto".to_owned());

    Ok(match format {
        TranscriptionResponseFormat::Text => (
            StatusCode::OK,
            [(header::CONTENT_TYPE, "text/plain; charset=utf-8")],
            parsed.text,
        )
            .into_response(),
        TranscriptionResponseFormat::Json => {
            (StatusCode::OK, Json(json!({ "text": parsed.text }))).into_response()
        }
        TranscriptionResponseFormat::Srt => (
            StatusCode::OK,
            [(header::CONTENT_TYPE, "text/plain; charset=utf-8")],
            format_segments_srt(&parsed.segments),
        )
            .into_response(),
        TranscriptionResponseFormat::Vtt => (
            StatusCode::OK,
            [(header::CONTENT_TYPE, "text/vtt; charset=utf-8")],
            format_segments_vtt(&parsed.segments),
        )
            .into_response(),
        TranscriptionResponseFormat::VerboseJson => (
            StatusCode::OK,
            Json(build_structured_transcription_json(
                task,
                &response_language,
                duration_s,
                &parsed,
                granularities,
                false,
            )),
        )
            .into_response(),
        TranscriptionResponseFormat::DiarizedJson => (
            StatusCode::OK,
            Json(build_structured_transcription_json(
                task,
                &response_language,
                duration_s,
                &parsed,
                granularities,
                true,
            )),
        )
            .into_response(),
    })
}

#[derive(Clone, Debug, Default, PartialEq)]
struct ParsedSegmentEmotion {
    dominant: Option<String>,
    confidence: Option<f64>,
    arousal: Option<f64>,
    valence: Option<f64>,
    dominance: Option<f64>,
}

impl ParsedSegmentEmotion {
    fn to_json(&self) -> Value {
        let mut map = serde_json::Map::new();
        if let Some(dom) = &self.dominant {
            map.insert("dominant".into(), json!(dom));
        }
        if let Some(conf) = self.confidence {
            map.insert("confidence".into(), json!(round_ms(conf)));
        }
        if let Some(v) = self.valence {
            map.insert("valence".into(), json!(round_ms(v)));
        }
        if let Some(a) = self.arousal {
            map.insert("arousal".into(), json!(round_ms(a)));
        }
        if let Some(d) = self.dominance {
            map.insert("dominance".into(), json!(round_ms(d)));
        }
        Value::Object(map)
    }
}

#[derive(Clone, Debug, PartialEq)]
struct ParsedAudioSegment {
    id: usize,
    start: f64,
    end: f64,
    text: String,
    speaker: Option<String>,
    emotion: Option<ParsedSegmentEmotion>,
}

#[derive(Clone, Debug, PartialEq)]
struct ParsedAudioWord {
    word: String,
    start: f64,
    end: f64,
    speaker: Option<String>,
}

#[derive(Clone, Debug, PartialEq)]
struct ParsedAudioEvent {
    index: Option<u32>,
    mid: Option<String>,
    label: String,
    start: f64,
    end: f64,
    confidence: f64,
}

#[derive(Clone, Debug, Default)]
struct ParsedTranscriptionOutput {
    text: String,
    detected_language: Option<String>,
    segments: Vec<ParsedAudioSegment>,
    audio_events: Vec<ParsedAudioEvent>,
    emotion_scores: Vec<(String, f64)>,
    vad_samples: Vec<(f64, f64, f64)>,
    prosody_metrics: Vec<(String, Value)>,
}

#[derive(Clone, Debug)]
enum AudioSpecialTag {
    Timestamp(f64),
    Language(String),
    Speaker(String),
    AudioEvent {
        index: Option<u32>,
        mid: Option<String>,
        label: String,
        confidence: f64,
        rel_range: Option<(f64, f64)>,
    },
    Emotion {
        label: String,
        confidence: f64,
    },
    Vad {
        arousal: f64,
        valence: f64,
        dominance: f64,
    },
    Prosody(Vec<(String, Value)>),
}

#[inline]
fn round_ms(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

fn normalize_speaker_label(raw: &str) -> String {
    let trimmed = raw.trim();
    if !trimmed.is_empty() && trimmed.bytes().all(|b| b.is_ascii_digit()) {
        if let Ok(num) = trimmed.parse::<u32>() {
            return format!("SPEAKER_{num:02}");
        }
    }
    trimmed.to_owned()
}

fn parse_structured_audio_tag(raw: &str, allowed_languages: &[String]) -> Option<AudioSpecialTag> {
    let inner = raw.strip_prefix("<|")?.strip_suffix("|>")?.trim();
    if inner.is_empty() {
        return None;
    }

    // 1. `<|SS.FF|>` timestamp tokens (`0.00..=30.00`).
    if let Some((sec_str, frac_str)) = inner.split_once('.')
        && !sec_str.is_empty()
        && sec_str.bytes().all(|b| b.is_ascii_digit())
        && frac_str.len() == 2
        && frac_str.bytes().all(|b| b.is_ascii_digit())
        && let Ok(secs) = inner.parse::<f64>()
        && (0.0..=30.0).contains(&secs)
    {
        return Some(AudioSpecialTag::Timestamp(secs));
    }

    // 2. `<|lang:xx|>` / `<|language:xx|>` or contract-declared `<|xx|>` language tokens.
    if let Some(code) = inner
        .strip_prefix("lang:")
        .or_else(|| inner.strip_prefix("language:"))
    {
        let code = code.trim();
        if !code.is_empty()
            && code.len() <= 32
            && code
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b' '))
        {
            let resolved = allowed_languages
                .iter()
                .find(|l| l.eq_ignore_ascii_case(code))
                .cloned()
                .unwrap_or_else(|| code.to_ascii_lowercase());
            return Some(AudioSpecialTag::Language(resolved));
        }
        return None;
    }
    if !inner.contains(':')
        && let Some(canon) = allowed_languages
            .iter()
            .find(|l| l.eq_ignore_ascii_case(inner))
    {
        return Some(AudioSpecialTag::Language(canon.clone()));
    }

    // 3. `<|speaker:...>` / `<|spk:...>`.
    if let Some(spk) = inner
        .strip_prefix("speaker:")
        .or_else(|| inner.strip_prefix("spk:"))
    {
        let spk = spk.trim();
        if !spk.is_empty() {
            return Some(AudioSpecialTag::Speaker(normalize_speaker_label(spk)));
        }
        return None;
    }

    // 4. `<|event:...>` / `<|audio_event:...>`.
    if let Some(rest) = inner
        .strip_prefix("event:")
        .or_else(|| inner.strip_prefix("audio_event:"))
    {
        let parts: Vec<&str> = rest.split(':').map(str::trim).collect();
        match parts.as_slice() {
            [idx_s, mid_s, label_s, conf_s, start_s, end_s] if !label_s.is_empty() => {
                if let (Ok(idx), Ok(conf), Ok(st), Ok(en)) = (
                    idx_s.parse::<u32>(),
                    conf_s.parse::<f64>(),
                    start_s.parse::<f64>(),
                    end_s.parse::<f64>(),
                ) && conf.is_finite()
                    && st.is_finite()
                    && en.is_finite()
                {
                    return Some(AudioSpecialTag::AudioEvent {
                        index: Some(idx),
                        mid: (!mid_s.is_empty()).then(|| (*mid_s).to_owned()),
                        label: (*label_s).to_owned(),
                        confidence: conf,
                        rel_range: Some((st.max(0.0), en.max(st.max(0.0)))),
                    });
                }
            }
            [label_s, conf_s, start_s, end_s] if !label_s.is_empty() => {
                if let (Ok(conf), Ok(st), Ok(en)) = (
                    conf_s.parse::<f64>(),
                    start_s.parse::<f64>(),
                    end_s.parse::<f64>(),
                ) && conf.is_finite()
                    && st.is_finite()
                    && en.is_finite()
                {
                    return Some(AudioSpecialTag::AudioEvent {
                        index: None,
                        mid: None,
                        label: (*label_s).to_owned(),
                        confidence: conf,
                        rel_range: Some((st.max(0.0), en.max(st.max(0.0)))),
                    });
                }
            }
            [idx_s, label_s, conf_s] if !label_s.is_empty() => {
                if let (Ok(idx), Ok(conf)) = (idx_s.parse::<u32>(), conf_s.parse::<f64>())
                    && conf.is_finite()
                {
                    return Some(AudioSpecialTag::AudioEvent {
                        index: Some(idx),
                        mid: None,
                        label: (*label_s).to_owned(),
                        confidence: conf,
                        rel_range: None,
                    });
                }
            }
            [label_s, conf_s] if !label_s.is_empty() => {
                if let Ok(conf) = conf_s.parse::<f64>()
                    && conf.is_finite()
                {
                    return Some(AudioSpecialTag::AudioEvent {
                        index: None,
                        mid: None,
                        label: (*label_s).to_owned(),
                        confidence: conf,
                        rel_range: None,
                    });
                }
            }
            [label_s] if !label_s.is_empty() => {
                return Some(AudioSpecialTag::AudioEvent {
                    index: None,
                    mid: None,
                    label: (*label_s).to_owned(),
                    confidence: 1.0,
                    rel_range: None,
                });
            }
            _ => {}
        }
        return None;
    }

    // 5. `<|emotion:LABEL:CONF|>` / `<|emo:LABEL:CONF|>`.
    if let Some(rest) = inner
        .strip_prefix("emotion:")
        .or_else(|| inner.strip_prefix("emo:"))
    {
        let rest = rest.trim();
        if let Some((label_s, conf_s)) = rest.rsplit_once(':')
            && let Ok(conf) = conf_s.trim().parse::<f64>()
            && conf.is_finite()
        {
            let label = label_s.trim();
            if !label.is_empty() {
                return Some(AudioSpecialTag::Emotion {
                    label: label.to_owned(),
                    confidence: conf,
                });
            }
        } else if !rest.is_empty() && !rest.contains(':') {
            return Some(AudioSpecialTag::Emotion {
                label: rest.to_owned(),
                confidence: 1.0,
            });
        }
        return None;
    }

    // 6. `<|vad:A:V:D|>`.
    if let Some(rest) = inner.strip_prefix("vad:") {
        let parts: Vec<&str> = rest.split(':').map(str::trim).collect();
        if let [a_s, v_s, d_s] = parts.as_slice()
            && let (Ok(a), Ok(v), Ok(d)) =
                (a_s.parse::<f64>(), v_s.parse::<f64>(), d_s.parse::<f64>())
            && a.is_finite()
            && v.is_finite()
            && d.is_finite()
        {
            return Some(AudioSpecialTag::Vad {
                arousal: a,
                valence: v,
                dominance: d,
            });
        }
        return None;
    }

    // 7. `<|prosody:...>`.
    if let Some(rest) = inner.strip_prefix("prosody:") {
        let rest = rest.trim();
        if rest.is_empty() {
            return None;
        }
        let mut pairs = Vec::new();
        if rest.contains('=') {
            for entry in rest.split([',', ';']) {
                if let Some((k, v)) = entry.split_once('=') {
                    let key = k.trim();
                    let val_s = v.trim();
                    if !key.is_empty() && !val_s.is_empty() {
                        let val = match val_s.parse::<f64>() {
                            Ok(num) if num.is_finite() => json!(round_ms(num)),
                            _ => json!(val_s),
                        };
                        pairs.push((key.to_owned(), val));
                    }
                }
            }
        } else {
            let parts: Vec<&str> = rest.split(':').map(str::trim).collect();
            match parts.as_slice() {
                [k, v]
                    if !k.is_empty()
                        && !v.is_empty()
                        && k.as_bytes()[0].is_ascii_alphabetic() =>
                {
                    let val = match v.parse::<f64>() {
                        Ok(num) if num.is_finite() => json!(round_ms(num)),
                        _ => json!(v),
                    };
                    pairs.push(((*k).to_owned(), val));
                }
                [l_mean, l_range, f0_med, f0_iqr] => {
                    for (name, raw_v) in [
                        ("loudness_dbfs_mean", *l_mean),
                        ("loudness_dbfs_range", *l_range),
                        ("pitch_hz_median", *f0_med),
                        ("pitch_hz_iqr", *f0_iqr),
                    ] {
                        if let Ok(num) = raw_v.parse::<f64>()
                            && num.is_finite()
                        {
                            pairs.push((name.to_owned(), json!(round_ms(num))));
                        }
                    }
                }
                [l_mean, l_range, f0_med, f0_iqr, voiced] => {
                    for (name, raw_v) in [
                        ("loudness_dbfs_mean", *l_mean),
                        ("loudness_dbfs_range", *l_range),
                        ("pitch_hz_median", *f0_med),
                        ("pitch_hz_iqr", *f0_iqr),
                        ("voiced_ratio", *voiced),
                    ] {
                        if let Ok(num) = raw_v.parse::<f64>()
                            && num.is_finite()
                        {
                            pairs.push((name.to_owned(), json!(round_ms(num))));
                        }
                    }
                }
                _ => {}
            }
        }
        if !pairs.is_empty() {
            return Some(AudioSpecialTag::Prosody(pairs));
        }
        return None;
    }

    None
}

fn is_special_or_structured_audio_token(
    frontend: &crate::frontend::Frontend,
    tok: u32,
    allowed_languages: &[String],
) -> bool {
    let Some(entry) = frontend
        .tokenizer()
        .get_added_vocabulary()
        .get_added_tokens_decoder()
        .get(&tok)
    else {
        return false;
    };
    entry.special || parse_structured_audio_tag(&entry.content, allowed_languages).is_some()
}

fn parse_transcription_chunks(
    frontend: &crate::frontend::Frontend,
    allowed_languages: &[String],
    total_duration_s: f64,
    chunks: &[(f64, f64, Vec<u32>)],
) -> Result<ParsedTranscriptionOutput> {
    let added_decoder = frontend
        .tokenizer()
        .get_added_vocabulary()
        .get_added_tokens_decoder();
    let mut output = ParsedTranscriptionOutput::default();
    let mut prev_global_end = 0.0f64;
    let mut active_speaker: Option<String> = None;

    for &(offset_s, chunk_dur_s, ref token_ids) in chunks {
        let chunk_end_s = (offset_s + chunk_dur_s).min(total_duration_s.max(offset_s + chunk_dur_s));
        let mut saw_timestamp = false;
        let mut open_seg_start: Option<f64> = None;
        let mut last_ts_abs: Option<f64> = None;
        let mut cur_seg_text = String::new();
        let mut cur_seg_emotion: Option<ParsedSegmentEmotion> = None;
        let mut chunk_text_pieces: Vec<String> = Vec::new();
        let mut pending_event_indices: Vec<usize> = Vec::new();
        let mut ordinary_run: Vec<u32> = Vec::new();

        let flush_run = |run: &mut Vec<u32>,
                         saw_ts: bool,
                         open_start: &mut Option<f64>,
                         last_ts: Option<f64>,
                         prev_end: f64,
                         seg_text: &mut String,
                         pieces: &mut Vec<String>|
         -> Result<()> {
            if run.is_empty() {
                return Ok(());
            }
            let decoded = frontend.decode(run, true)?;
            run.clear();
            if !decoded.is_empty() {
                if saw_ts && open_start.is_none() {
                    *open_start = Some(last_ts.unwrap_or(offset_s).max(prev_end));
                }
                seg_text.push_str(&decoded);
                pieces.push(decoded);
            }
            Ok(())
        };

        for &tok in token_ids {
            let Some(added) = added_decoder.get(&tok) else {
                ordinary_run.push(tok);
                continue;
            };
            let parsed_tag = parse_structured_audio_tag(&added.content, allowed_languages);
            if parsed_tag.is_none() && !added.special {
                ordinary_run.push(tok);
                continue;
            }
            flush_run(
                &mut ordinary_run,
                saw_timestamp,
                &mut open_seg_start,
                last_ts_abs,
                prev_global_end,
                &mut cur_seg_text,
                &mut chunk_text_pieces,
            )?;
            let Some(tag) = parsed_tag else {
                // Other `special: true` control tokens (such as `<|startoftranscript|>`,
                // `<|transcribe|>`, `<|notimestamps|>`) are stripped without splitting text.
                continue;
            };
            match tag {
                AudioSpecialTag::Timestamp(rel_secs) => {
                    saw_timestamp = true;
                    let abs_t = round_ms(
                        (offset_s + rel_secs)
                            .min(total_duration_s.max(chunk_end_s))
                            .max(prev_global_end),
                    );
                    for idx in pending_event_indices.drain(..) {
                        if let Some(ev) = output.audio_events.get_mut(idx) {
                            ev.end = round_ms(abs_t.max(ev.start));
                        }
                    }
                    if let Some(start) = open_seg_start.take() {
                        let end = round_ms(abs_t.max(start));
                        if !cur_seg_text.trim().is_empty() {
                            output.segments.push(ParsedAudioSegment {
                                id: output.segments.len(),
                                start: round_ms(start),
                                end,
                                text: std::mem::take(&mut cur_seg_text),
                                speaker: active_speaker.clone(),
                                emotion: cur_seg_emotion.take(),
                            });
                            prev_global_end = end;
                        } else {
                            cur_seg_text.clear();
                        }
                    } else {
                        open_seg_start = Some(abs_t);
                    }
                    last_ts_abs = Some(abs_t);
                }
                AudioSpecialTag::Language(lang) => {
                    if output.detected_language.is_none() {
                        output.detected_language = Some(lang);
                    }
                }
                AudioSpecialTag::Speaker(spk) => {
                    // If a speaker change happens mid-segment while text has already accumulated,
                    // close the previous speaker's segment at the most recent timestamp boundary.
                    if !cur_seg_text.trim().is_empty() && active_speaker.as_ref() != Some(&spk) {
                        let start = open_seg_start
                            .take()
                            .or(last_ts_abs)
                            .unwrap_or(offset_s)
                            .max(prev_global_end);
                        let end = round_ms(last_ts_abs.unwrap_or(start).max(start));
                        output.segments.push(ParsedAudioSegment {
                            id: output.segments.len(),
                            start: round_ms(start),
                            end,
                            text: std::mem::take(&mut cur_seg_text),
                            speaker: active_speaker.clone(),
                            emotion: cur_seg_emotion.take(),
                        });
                        prev_global_end = end;
                    }
                    active_speaker = Some(spk);
                }
                AudioSpecialTag::AudioEvent {
                    index,
                    mid,
                    label,
                    confidence,
                    rel_range,
                } => {
                    if let Some((rel_st, rel_en)) = rel_range {
                        let st = round_ms((offset_s + rel_st).min(total_duration_s.max(chunk_end_s)));
                        let en = round_ms(
                            (offset_s + rel_en)
                                .min(total_duration_s.max(chunk_end_s))
                                .max(st),
                        );
                        output.audio_events.push(ParsedAudioEvent {
                            index,
                            mid,
                            label,
                            start: st,
                            end: en,
                            confidence: round_ms(confidence),
                        });
                    } else {
                        let st = round_ms(
                            open_seg_start
                                .or(last_ts_abs)
                                .unwrap_or(offset_s)
                                .max(offset_s),
                        );
                        let ev_idx = output.audio_events.len();
                        output.audio_events.push(ParsedAudioEvent {
                            index,
                            mid,
                            label,
                            start: st,
                            end: round_ms(chunk_end_s.max(st)),
                            confidence: round_ms(confidence),
                        });
                        pending_event_indices.push(ev_idx);
                    }
                }
                AudioSpecialTag::Emotion { label, confidence } => {
                    let emo = cur_seg_emotion.get_or_insert_with(ParsedSegmentEmotion::default);
                    emo.dominant = Some(label.clone());
                    emo.confidence = Some(confidence);
                    output.emotion_scores.push((label, confidence));
                }
                AudioSpecialTag::Vad {
                    arousal,
                    valence,
                    dominance,
                } => {
                    let emo = cur_seg_emotion.get_or_insert_with(ParsedSegmentEmotion::default);
                    emo.arousal = Some(arousal);
                    emo.valence = Some(valence);
                    emo.dominance = Some(dominance);
                    output.vad_samples.push((arousal, valence, dominance));
                }
                AudioSpecialTag::Prosody(pairs) => {
                    output.prosody_metrics.extend(pairs);
                }
            }
        }

        flush_run(
            &mut ordinary_run,
            saw_timestamp,
            &mut open_seg_start,
            last_ts_abs,
            prev_global_end,
            &mut cur_seg_text,
            &mut chunk_text_pieces,
        )?;
        for idx in pending_event_indices.drain(..) {
            if let Some(ev) = output.audio_events.get_mut(idx) {
                ev.end = round_ms(chunk_end_s.max(ev.start));
            }
        }

        if saw_timestamp {
            if !cur_seg_text.trim().is_empty() {
                let start = round_ms(
                    open_seg_start
                        .or(last_ts_abs)
                        .unwrap_or(offset_s)
                        .max(prev_global_end),
                );
                let end = round_ms(chunk_end_s.max(start));
                output.segments.push(ParsedAudioSegment {
                    id: output.segments.len(),
                    start,
                    end,
                    text: cur_seg_text,
                    speaker: active_speaker.clone(),
                    emotion: cur_seg_emotion.take(),
                });
                prev_global_end = end;
            }
        } else {
            let chunk_clean = chunk_text_pieces.concat();
            if !chunk_clean.trim().is_empty() {
                let start = round_ms(offset_s.max(prev_global_end));
                let end = round_ms(chunk_end_s.max(start));
                output.segments.push(ParsedAudioSegment {
                    id: output.segments.len(),
                    start,
                    end,
                    text: chunk_clean,
                    speaker: active_speaker.clone(),
                    emotion: cur_seg_emotion.take(),
                });
                prev_global_end = end;
            }
        }

        let chunk_joined = chunk_text_pieces.concat();
        let trimmed = chunk_joined.trim();
        if !trimmed.is_empty() {
            if !output.text.is_empty() {
                output.text.push(' ');
            }
            output.text.push_str(trimmed);
        }
    }

    Ok(output)
}

fn interpolate_words_from_segments(
    segments: &[ParsedAudioSegment],
    default_speaker: Option<&str>,
) -> Vec<ParsedAudioWord> {
    let mut words = Vec::new();
    for seg in segments {
        let tokens: Vec<&str> = seg.text.split_whitespace().collect();
        if tokens.is_empty() {
            continue;
        }
        let weights: Vec<usize> = tokens.iter().map(|w| w.chars().count().max(1)).collect();
        let total_weight: usize = weights.iter().sum();
        let seg_dur = (seg.end - seg.start).max(0.0);
        let speaker = seg
            .speaker
            .clone()
            .or_else(|| default_speaker.map(str::to_owned));
        let mut cum_weight = 0usize;
        for (word, weight) in tokens.into_iter().zip(weights) {
            let w_start = round_ms(seg.start + seg_dur * (cum_weight as f64 / total_weight as f64));
            cum_weight += weight;
            let w_end = round_ms(
                (seg.start + seg_dur * (cum_weight as f64 / total_weight as f64)).max(w_start),
            );
            words.push(ParsedAudioWord {
                word: word.to_owned(),
                start: w_start,
                end: w_end,
                speaker: speaker.clone(),
            });
        }
    }
    words
}

fn format_subtitle_timestamp(secs: f64, comma_decimal: bool) -> String {
    let total_ms = (secs.max(0.0) * 1000.0).round() as u64;
    let ms = total_ms % 1000;
    let total_s = total_ms / 1000;
    let s = total_s % 60;
    let m = (total_s / 60) % 60;
    let h = total_s / 3600;
    let sep = if comma_decimal { ',' } else { '.' };
    format!("{h:02}:{m:02}:{s:02}{sep}{ms:03}")
}

fn format_segments_srt(segments: &[ParsedAudioSegment]) -> String {
    let mut out = String::new();
    let mut idx = 1usize;
    for seg in segments {
        let text = seg.text.trim();
        if text.is_empty() {
            continue;
        }
        use std::fmt::Write as _;
        let _ = writeln!(
            &mut out,
            "{idx}\n{} --> {}\n{text}\n",
            format_subtitle_timestamp(seg.start, true),
            format_subtitle_timestamp(seg.end, true),
        );
        idx += 1;
    }
    out
}

fn format_segments_vtt(segments: &[ParsedAudioSegment]) -> String {
    let mut out = String::from("WEBVTT\n");
    for seg in segments {
        let text = seg.text.trim();
        if text.is_empty() {
            continue;
        }
        use std::fmt::Write as _;
        let _ = write!(
            &mut out,
            "\n{} --> {}\n{text}\n",
            format_subtitle_timestamp(seg.start, false),
            format_subtitle_timestamp(seg.end, false),
        );
    }
    out
}

fn build_structured_transcription_json(
    task: TranscriptionTask,
    language: &str,
    duration_s: f64,
    parsed: &ParsedTranscriptionOutput,
    granularities: TimestampGranularities,
    diarized: bool,
) -> Value {
    let default_speaker = diarized.then_some("SPEAKER_00");
    let segments_json: Vec<Value> = parsed
        .segments
        .iter()
        .map(|seg| {
            let mut obj = serde_json::Map::new();
            obj.insert("id".into(), json!(seg.id));
            obj.insert("start".into(), json!(seg.start));
            obj.insert("end".into(), json!(seg.end));
            obj.insert("text".into(), json!(seg.text));
            if let Some(spk) = seg.speaker.as_deref().or(default_speaker) {
                obj.insert("speaker".into(), json!(spk));
            }
            if let Some(emo) = &seg.emotion {
                obj.insert("emotion".into(), emo.to_json());
            }
            Value::Object(obj)
        })
        .collect();

    let mut root = serde_json::Map::new();
    root.insert("task".into(), json!(task.as_str()));
    root.insert("language".into(), json!(language));
    root.insert("duration".into(), json!(duration_s));
    root.insert("text".into(), json!(parsed.text));
    root.insert("segments".into(), Value::Array(segments_json));

    if granularities.word {
        let words = interpolate_words_from_segments(&parsed.segments, default_speaker);
        let words_json: Vec<Value> = words
            .into_iter()
            .map(|w| {
                let mut obj = serde_json::Map::new();
                obj.insert("word".into(), json!(w.word));
                obj.insert("start".into(), json!(w.start));
                obj.insert("end".into(), json!(w.end));
                if let Some(spk) = w.speaker {
                    obj.insert("speaker".into(), json!(spk));
                }
                Value::Object(obj)
            })
            .collect();
        root.insert("words".into(), Value::Array(words_json));
    }

    if !parsed.audio_events.is_empty() {
        let events_json: Vec<Value> = parsed
            .audio_events
            .iter()
            .map(|ev| {
                let mut obj = serde_json::Map::new();
                if let Some(idx) = ev.index {
                    obj.insert("index".into(), json!(idx));
                }
                if let Some(mid) = &ev.mid {
                    obj.insert("mid".into(), json!(mid));
                }
                obj.insert("label".into(), json!(ev.label));
                obj.insert("start".into(), json!(ev.start));
                obj.insert("end".into(), json!(ev.end));
                obj.insert("confidence".into(), json!(ev.confidence));
                Value::Object(obj)
            })
            .collect();
        root.insert("audio_events".into(), Value::Array(events_json));
    }

    let has_paralinguistics = !parsed.emotion_scores.is_empty()
        || !parsed.vad_samples.is_empty()
        || !parsed.prosody_metrics.is_empty();
    if has_paralinguistics {
        let mut para = serde_json::Map::new();
        let word_count = parsed.text.split_whitespace().count();
        let voiced_dur: f64 = parsed
            .segments
            .iter()
            .map(|s| (s.end - s.start).max(0.0))
            .sum();
        let denom = if voiced_dur > 0.0 {
            voiced_dur
        } else {
            duration_s
        };
        if denom > 0.0 {
            para.insert(
                "speaking_rate_wps".into(),
                json!(round_ms(word_count as f64 / denom)),
            );
        }
        for (k, v) in &parsed.prosody_metrics {
            para.insert(k.clone(), v.clone());
        }
        if !parsed.emotion_scores.is_empty() || !parsed.vad_samples.is_empty() {
            let mut emo_obj = serde_json::Map::new();
            if !parsed.emotion_scores.is_empty() {
                let mut probs = serde_json::Map::new();
                let mut best: Option<(&str, f64)> = None;
                for (label, score) in &parsed.emotion_scores {
                    probs.insert(label.clone(), json!(round_ms(*score)));
                    if best.is_none_or(|(_, b)| *score > b) {
                        best = Some((label.as_str(), *score));
                    }
                }
                if let Some((dom, conf)) = best {
                    emo_obj.insert("dominant".into(), json!(dom));
                    emo_obj.insert("confidence".into(), json!(round_ms(conf)));
                }
                emo_obj.insert("probabilities".into(), Value::Object(probs));
            }
            if !parsed.vad_samples.is_empty() {
                let n = parsed.vad_samples.len() as f64;
                let (sum_a, sum_v, sum_d) = parsed
                    .vad_samples
                    .iter()
                    .fold((0.0, 0.0, 0.0), |(a, v, d), &(sa, sv, sd)| {
                        (a + sa, v + sv, d + sd)
                    });
                emo_obj.insert("valence".into(), json!(round_ms(sum_v / n)));
                emo_obj.insert("arousal".into(), json!(round_ms(sum_a / n)));
                emo_obj.insert("dominance".into(), json!(round_ms(sum_d / n)));
            }
            para.insert("emotion".into(), Value::Object(emo_obj));
        }
        root.insert("paralinguistics".into(), Value::Object(para));
    }

    Value::Object(root)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn voice_store_roundtrip_and_path_traversal_rejection() {
        let dir = std::env::temp_dir().join(format!(
            "flare-voice-store-test-{}-{}",
            std::process::id(),
            unix_now_secs()
        ));
        let _ = fs::remove_dir_all(&dir);
        let store = VoiceStore::new(dir.clone()).unwrap();
        let audio = PreparedAudioInput {
            sample_rate: 24_000,
            channels: 1,
            samples_per_channel: 64,
            planar: (0..64).map(|i| (i as f32 / 64.0) * 0.5).collect(),
        };
        let record = store
            .insert("alice".to_owned(), Some("hello world".to_owned()), &audio)
            .unwrap();
        assert!(record.id.starts_with("voice_"));
        assert_eq!(record.object, "audio.voice");
        assert_eq!(record.name, "alice");
        assert_eq!(record.ref_text.as_deref(), Some("hello world"));

        let listed = store.list();
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].id, record.id);

        let (loaded_rec, loaded_audio) = store.get(&record.id).unwrap().unwrap();
        assert_eq!(loaded_rec.id, record.id);
        assert_eq!(loaded_audio.sample_rate, 24_000);
        assert_eq!(loaded_audio.channels, 1);
        assert_eq!(loaded_audio.samples_per_channel, 64);

        assert!(store.get("../etc/passwd").is_err());
        assert!(store.delete("voice_../../bad").is_err());
        assert!(store.insert("bad/name".into(), None, &audio).is_err());
        assert!(store.insert("bad\\name".into(), None, &audio).is_err());
        assert!(store.insert("speaker..v2".into(), None, &audio).is_err());

        // Voices whose user-chosen name starts with `voice_` must resolve and delete by name.
        let prefixed = store
            .insert("voice_alice".to_owned(), None, &audio)
            .unwrap();
        assert_ne!(prefixed.id, "voice_alice");
        assert_eq!(
            store.resolve("voice_alice").unwrap().unwrap().0.id,
            prefixed.id
        );
        assert_eq!(
            store.delete("voice_alice").unwrap().as_deref(),
            Some(prefixed.id.as_str())
        );
        assert!(store.delete("voice_alice").unwrap().is_none());

        // Corrupt/hand-edited JSON with a traversal `record.id` must be ignored by list/resolve/delete.
        let corrupt = VoiceRecord {
            id: "../escape".into(),
            object: "audio.voice".into(),
            name: "corrupt_target".into(),
            created_at: 1,
            sample_rate: 24_000,
            channels: 1,
            samples: 64,
            ref_text: None,
        };
        fs::write(
            dir.join("corrupt.json"),
            serde_json::to_vec(&corrupt).unwrap(),
        )
        .unwrap();
        assert!(store.list().iter().all(|r| r.name != "corrupt_target"));
        assert!(store.resolve("corrupt_target").unwrap().is_none());
        assert!(store.delete("corrupt_target").unwrap().is_none());

        assert_eq!(
            store.delete(&record.id).unwrap().as_deref(),
            Some(record.id.as_str())
        );
        assert!(store.delete(&record.id).unwrap().is_none());
        assert!(store.list().is_empty());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn prepare_reference_audio_bounds_length_before_resampling() {
        let speech = SpeechCapabilities {
            languages: vec![],
            default_language: String::new(),
            supports_instructions: false,
            default_max_tokens_per_input_token: 0,
            default_max_tokens_offset: 0,
            supports_ref_text: false,
            voice_cloning: true,
            audio_input_sample_rate: 24_000,
            audio_input_channels: 1,
            audio_input_max_samples: 4_096,
        };
        // 50,000 samples at 1 Hz upsampled to 24 kHz would allocate ~4.8 GiB if unbounded.
        let low_rate = vec![0.1f32; 50_000];
        let err = prepare_reference_audio_pcm(&speech, 1, 1, &low_rate)
            .expect_err("low-rate oversized WAV must fail before resampling");
        assert!(matches!(err, Error::Admission(AdmissionError::Invalid(_))));

        // Matching geometry exceeding max_samples is rejected before cloning.
        let exact_too_long = vec![0.1f32; 4_097];
        let err = prepare_reference_audio_pcm(&speech, 1, 24_000, &exact_too_long)
            .expect_err("matching geometry exceeding max_samples must fail");
        assert!(matches!(err, Error::Admission(AdmissionError::Invalid(_))));

        // Valid resampling within bounds succeeds.
        let ok = prepare_reference_audio_pcm(&speech, 1, 16_000, &vec![0.25f32; 1_000]).unwrap();
        assert_eq!(ok.sample_rate, 24_000);
        assert_eq!(ok.channels, 1);
        assert_eq!(ok.samples_per_channel, 1_500);
    }

    #[test]
    fn prompt_cache_salt_separates_raw_and_speech_namespaces_and_chunks_pcm() {
        let base_prompt = |cache_salt: Option<&str>, audio: Option<PreparedAudioInput>| Prompt {
            tokens: vec![1, 2, 3],
            message_boundaries: vec![],
            data: PromptData {
                audio_reference: audio,
                ..Default::default()
            },
            conditioned_inputs: vec![],
            conditioning: vec![],
            sampling: SamplingParameters::default(),
            core_parameters: Default::default(),
            max_new_tokens: 4,
            reasoning_cut: None,
            stop_sequences: vec![],
            stop_strings: vec![],
            grammar: None,
            tml_guard: None,
            ignore_eos: false,
            cache_salt: cache_salt.map(str::to_owned),
            logprobs: false,
            logprob_token_ids: vec![],
            prompt_logprobs: false,
            prefill_only: false,
            preserve_message_anchor: false,
            defer_uneconomical_anchor: false,
            cache_write_policy: Default::default(),
            handoff_put: None,
            prefix_handoff: None,
            prederived_cache_salt: None,
        };

        // Ordinary non-speech salt borrows without allocation.
        let ordinary = base_prompt(Some("tenant-a"), None);
        assert!(ordinary.derive_cache_salt().is_none());
        assert_eq!(
            ordinary.effective_cache_salt(),
            Some(std::borrow::Cow::Borrowed("tenant-a"))
        );

        // Multi-chunk PCM (>1024 f32 samples) hashes deterministically, normalizes -0.0,
        // and detects differences in later chunks.
        let mut pcm_a = vec![0.0f32; 2_500];
        pcm_a[2_000] = 0.25;
        let mut pcm_neg_zero = pcm_a.clone();
        pcm_neg_zero[0] = -0.0;
        let mut pcm_b = pcm_a.clone();
        pcm_b[2_499] = 0.5;
        let mk_audio = |planar: Vec<f32>| PreparedAudioInput {
            sample_rate: 24_000,
            channels: 1,
            samples_per_channel: planar.len(),
            planar,
        };
        let speech_a = base_prompt(None, Some(mk_audio(pcm_a)));
        let speech_neg = base_prompt(None, Some(mk_audio(pcm_neg_zero)));
        let speech_b = base_prompt(None, Some(mk_audio(pcm_b)));
        let salt_a = speech_a.derive_cache_salt().unwrap();
        assert_eq!(salt_a, speech_neg.derive_cache_salt().unwrap());
        assert_ne!(salt_a, speech_b.derive_cache_salt().unwrap());

        // Non-speech prompt passing the literal speech salt cannot collide with speech_a.
        let spoofed = base_prompt(Some(&salt_a), None);
        let escaped = spoofed.derive_cache_salt().unwrap();
        assert_ne!(escaped, salt_a);
        assert!(escaped.starts_with("flare-raw-v1:"));

        // Escaping is injective on raw salts already starting with flare-raw-v1:.
        let raw_prefixed = base_prompt(Some(&escaped), None);
        assert_ne!(raw_prefixed.derive_cache_salt().unwrap(), escaped);
    }

    #[test]
    fn response_format_and_stream_format_parsing() {
        assert_eq!(AudioResponseFormat::parse(None).unwrap(), AudioResponseFormat::Wav);
        assert_eq!(AudioResponseFormat::parse(Some("wav")).unwrap(), AudioResponseFormat::Wav);
        assert_eq!(AudioResponseFormat::parse(Some("pcm")).unwrap(), AudioResponseFormat::Pcm);
        assert_eq!(AudioResponseFormat::parse(Some("flac")).unwrap(), AudioResponseFormat::Flac);
        assert!(matches!(
            AudioResponseFormat::parse(Some("mp3")),
            Err(Error::Admission(AdmissionError::Feature(_)))
        ));
        assert!(matches!(
            AudioResponseFormat::parse(Some("opus")),
            Err(Error::Admission(AdmissionError::Feature(_)))
        ));
        assert!(matches!(
            AudioResponseFormat::parse(Some("aac")),
            Err(Error::Admission(AdmissionError::Feature(_)))
        ));
        assert_eq!(StreamFormat::parse(None).unwrap(), StreamFormat::Audio);
        assert_eq!(StreamFormat::parse(Some("sse")).unwrap(), StreamFormat::Sse);
        assert!(StreamFormat::parse(Some("bogus")).is_err());
    }

    #[tokio::test]
    async fn error_response_uses_shared_server_status_codes() {
        for (error, expected_status, expected_code) in [
            (
                Error::admission(AdmissionError::Unavailable, "sleeping"),
                StatusCode::SERVICE_UNAVAILABLE,
                "server_unavailable",
            ),
            (
                Error::admission(AdmissionError::Capacity, "full"),
                StatusCode::SERVICE_UNAVAILABLE,
                "capacity_exhausted",
            ),
            (
                Error::admission(AdmissionError::Conflict, "busy"),
                StatusCode::CONFLICT,
                "conflict",
            ),
            (
                Error::admission(AdmissionError::Context, "too long"),
                StatusCode::BAD_REQUEST,
                "context_length_exceeded",
            ),
            (
                Error::admission(AdmissionError::Invalid, "bad"),
                StatusCode::BAD_REQUEST,
                "invalid_request",
            ),
            (
                Error::admission(AdmissionError::Feature, "unsupported"),
                StatusCode::BAD_REQUEST,
                "unsupported_feature",
            ),
            (
                Error::from("internal failure"),
                StatusCode::INTERNAL_SERVER_ERROR,
                "server_error",
            ),
        ] {
            let response = error_response(&error);
            assert_eq!(response.status(), expected_status);
            let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
                .await
                .unwrap();
            let body: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(body["error"]["code"], expected_code);
        }
    }

    #[test]
    fn voice_store_enforces_quota_and_avoids_cross_instance_id_collisions() {
        let dir = std::env::temp_dir().join(format!(
            "flare-voice-store-quota-{}-{}",
            std::process::id(),
            super::super::images::os_random_seed()
        ));
        let _ = fs::remove_dir_all(&dir);
        let mut store_a = VoiceStore::new(dir.clone()).unwrap();
        let store_b = VoiceStore::new(dir.clone()).unwrap();
        store_a.max_voices = 2;
        let audio = PreparedAudioInput {
            sample_rate: 24_000,
            channels: 1,
            samples_per_channel: 32,
            planar: vec![0.25; 32],
        };
        let r1 = store_a.insert("first".into(), None, &audio).unwrap();
        let r2 = store_b.insert("second".into(), None, &audio).unwrap();
        assert_ne!(r1.id, r2.id);
        assert_eq!(store_a.list().len(), 2);
        let err = store_a.insert("third".into(), None, &audio).unwrap_err();
        assert!(matches!(err, Error::Admission(AdmissionError::Capacity(_))));
        let _ = fs::remove_dir_all(&dir);
    }

    #[derive(Clone, Debug)]
    struct RecordedAudioSub {
        kind: crate::execution::GraphKind,
        uploads: std::collections::HashMap<String, Vec<u8>>,
    }

    struct MockAudioConfig {
        /// Number of decode steps to emit before setting `status = 2` (finished).
        decode_steps: usize,
        /// Optional decode step (1-based) on which to inject a device error (`status = 3`).
        fail_on_decode_step: Option<usize>,
        /// Optional gate that stalls `poll()` while `true`.
        hold_poll: Option<Arc<std::sync::atomic::AtomicBool>>,
        /// Optional gate that stalls `poll()` on a failing completion (`status == 3`) while `true`.
        hold_before_fail: Option<Arc<std::sync::atomic::AtomicBool>>,
        /// Optional EOS token ID to emit on the final decode step (`st.decode_steps_done >= decode_steps`).
        terminal_eos_token: Option<i64>,
        /// Optional FIFO queue of scripted token sequences popped once per newly sampled generation.
        scripted_sequences: std::collections::VecDeque<Vec<i64>>,
    }

    impl Default for MockAudioConfig {
        fn default() -> Self {
            Self {
                decode_steps: 2,
                fail_on_decode_step: None,
                hold_poll: None,
                hold_before_fail: None,
                terminal_eos_token: None,
                scripted_sequences: std::collections::VecDeque::new(),
            }
        }
    }

    #[derive(Clone, Default)]
    struct SlotState {
        generation: i64,
        consumed: i64,
        generated: i64,
        decode_steps_done: usize,
        scripted: Option<Vec<i64>>,
        scripted_cursor: usize,
    }

    struct MockAudioExecutor {
        manifest: crate::execution::ExecutionManifest,
        next_fence: u64,
        pending: std::collections::VecDeque<crate::execution::FrameCompletion>,
        slots: Vec<SlotState>,
        recorded: Arc<Mutex<Vec<RecordedAudioSub>>>,
        cfg: Arc<Mutex<MockAudioConfig>>,
        max_samples_per_step: usize,
    }

    impl MockAudioExecutor {
        fn new(
            manifest: crate::execution::ExecutionManifest,
            recorded: Arc<Mutex<Vec<RecordedAudioSub>>>,
            cfg: Arc<Mutex<MockAudioConfig>>,
            max_samples_per_step: usize,
        ) -> Self {
            let cap = manifest.request_capacity();
            Self {
                manifest,
                next_fence: 1,
                pending: std::collections::VecDeque::new(),
                slots: vec![SlotState::default(); cap],
                recorded,
                cfg,
                max_samples_per_step,
            }
        }
    }

    impl super::super::runtime::RuntimeExecutor for MockAudioExecutor {
        fn manifest(&self) -> &crate::execution::ExecutionManifest {
            &self.manifest
        }

        fn can_submit_step(&self, _graph: usize, _empty: bool, _feedback: bool) -> bool {
            self.pending.is_empty()
        }

        fn next_fence(&self) -> Result<crate::cache::Fence> {
            Ok(crate::cache::Fence(self.next_fence))
        }

        fn submit_step(
            &mut self,
            graph_index: usize,
            uploads: &[crate::execution::Upload<'_>],
            _empty: bool,
            _feedback: bool,
        ) -> Result<Option<crate::cache::Fence>> {
            use crate::execution::{
                BufferReadback, CompletionRecord, Dtype, ExecutionTiming, FrameCompletion,
                GraphKind, TokenVector,
            };
            let fence = crate::cache::Fence(self.next_fence);
            self.next_fence += 1;
            let graph = &self.manifest.graphs[graph_index];
            let mut upload_map: std::collections::HashMap<String, Vec<u8>> =
                std::collections::HashMap::new();
            for u in uploads {
                let entry = upload_map.entry(u.buffer.to_owned()).or_default();
                let end = u.offset + u.bytes.len();
                if entry.len() < end {
                    entry.resize(end, 0);
                }
                entry[u.offset..end].copy_from_slice(u.bytes);
            }
            self.recorded.lock().unwrap().push(RecordedAudioSub {
                kind: graph.kind,
                uploads: upload_map.clone(),
            });

            let read_i32_vec = |name: &str| -> Vec<i32> {
                upload_map
                    .get(name)
                    .map(|b| {
                        b.chunks_exact(4)
                            .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
                            .collect()
                    })
                    .unwrap_or_default()
            };
            let read_i64_vec = |name: &str| -> Vec<i64> {
                upload_map
                    .get(name)
                    .map(|b| {
                        b.chunks_exact(8)
                            .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
                            .collect()
                    })
                    .unwrap_or_default()
            };

            let cap = self.manifest.request_capacity();
            let mut records = vec![CompletionRecord::default(); cap];
            for rec in &mut records {
                rec.vector = Some(TokenVector {
                    emitted_count: 0,
                    offered_drafts: 0,
                    accepted_drafts: 0,
                    copy_offered_mask: 0,
                    model_reserved: -1,
                    draft_cache_consumed: -1,
                    verification_width: 1,
                    tokens: vec![-1; self.manifest.completion_token_capacity],
                });
            }

            let mut outputs = Vec::new();
            let audio_out_buf = graph.output_bindings.first().map(|o| o.buffer_name.as_str());
            let has_audio_out = audio_out_buf.is_some();

            if graph.kind == GraphKind::AudioEncode {
                let slot = read_i32_vec("ae_slot")[0] as usize;
                let generation = read_i64_vec("ae_gen")[0];
                let st = &mut self.slots[slot];
                if st.generation != generation {
                    let scripted = self.cfg.lock().unwrap().scripted_sequences.pop_front();
                    *st = SlotState {
                        generation,
                        consumed: 0,
                        generated: 0,
                        decode_steps_done: 0,
                        scripted,
                        scripted_cursor: 0,
                    };
                }
                records[slot] = CompletionRecord {
                    generation,
                    submission_sequence: fence.0 as i64,
                    consumed_tokens: st.consumed,
                    generated_tokens: st.generated,
                    token_id: -1,
                    status: 1,
                    error_code: 0,
                    reserved: 0,
                    vector: Some(TokenVector {
                        emitted_count: 0,
                        offered_drafts: 0,
                        accepted_drafts: 0,
                        copy_offered_mask: 0,
                        model_reserved: -1,
                        draft_cache_consumed: -1,
                        verification_width: 1,
                        tokens: vec![-1; self.manifest.completion_token_capacity],
                    }),
                };
            } else {
                let (live_rows, slots_row, gens_row) =
                    if matches!(graph.kind, GraphKind::Init | GraphKind::Restore) {
                        (
                            read_i32_vec("admission_count").first().copied().unwrap_or(0) as usize,
                            read_i32_vec("admission_slots"),
                            read_i64_vec("admission_generations"),
                        )
                    } else {
                        (
                            read_i32_vec("live_rows").first().copied().unwrap_or(0) as usize,
                            read_i32_vec("row_slot_ids"),
                            read_i64_vec("row_generations"),
                        )
                    };
                let q_lens = read_i32_vec("query_lengths");
                let sample_flags = read_i32_vec("sample_enabled");
                let expected_consumed = read_i32_vec("state_expected_consumed");
                let cfg_snap = self.cfg.lock().unwrap();
                let target_decode_steps = cfg_snap.decode_steps;
                let fail_step = cfg_snap.fail_on_decode_step;
                let terminal_eos = cfg_snap.terminal_eos_token;
                drop(cfg_snap);

                let mut audio_pcm = if has_audio_out {
                    vec![0.0f32; graph.batch_capacity * self.max_samples_per_step]
                } else {
                    Vec::new()
                };

                for row in 0..live_rows {
                    let slot = slots_row[row] as usize;
                    let generation = gens_row[row];
                    let st = &mut self.slots[slot];
                    if st.generation != generation {
                        let scripted = self.cfg.lock().unwrap().scripted_sequences.pop_front();
                        *st = SlotState {
                            generation,
                            consumed: 0,
                            generated: 0,
                            decode_steps_done: 0,
                            scripted,
                            scripted_cursor: 0,
                        };
                    }
                    let mut emitted_token: i64 = -1;
                    let mut emitted_count: i64 = 0;
                    let mut status: i64 = 1;
                    let mut error_code: i64 = 0;
                    let mut audio_samples: i64 = 0;

                    match graph.kind {
                        GraphKind::Init => {}
                        GraphKind::Restore => {
                            let restore_len = expected_consumed.get(row).copied().unwrap_or(0);
                            st.consumed = i64::from(restore_len);
                        }
                        GraphKind::Snapshot => {}
                        GraphKind::Prefill | GraphKind::TerminalPrefill => {
                            let q = i64::from(q_lens.get(row).copied().unwrap_or(0));
                            st.consumed += q;
                            if sample_flags.get(row).copied().unwrap_or(0) != 0 {
                                st.generated += 1;
                                if let Some(seq) = &st.scripted {
                                    emitted_token = seq.get(st.scripted_cursor).copied().unwrap_or(65);
                                    st.scripted_cursor += 1;
                                    if st.scripted_cursor >= seq.len() {
                                        status = 2;
                                    }
                                } else {
                                    emitted_token = 65;
                                }
                                emitted_count = 1;
                                if has_audio_out {
                                    audio_samples = 32;
                                    let base = row * self.max_samples_per_step;
                                    for i in 0..32 {
                                        audio_pcm[base + i] = 0.25;
                                    }
                                }
                            }
                        }
                        GraphKind::Resume => {
                            st.generated += 1;
                            if let Some(seq) = &st.scripted {
                                emitted_token = seq.get(st.scripted_cursor).copied().unwrap_or(65);
                                st.scripted_cursor += 1;
                                if st.scripted_cursor >= seq.len() {
                                    status = 2;
                                }
                            } else {
                                emitted_token = 65;
                            }
                            emitted_count = 1;
                        }
                        GraphKind::Decode => {
                            st.decode_steps_done += 1;
                            if fail_step == Some(st.decode_steps_done) {
                                status = 3;
                                error_code = 7;
                            } else {
                                st.consumed += 1;
                                st.generated += 1;
                                if let Some(seq) = &st.scripted {
                                    emitted_token = seq.get(st.scripted_cursor).copied().unwrap_or(66);
                                    st.scripted_cursor += 1;
                                    if st.scripted_cursor >= seq.len() {
                                        status = 2;
                                    }
                                } else {
                                    emitted_token = 66 + (st.decode_steps_done as i64 % 20);
                                    if st.decode_steps_done >= target_decode_steps {
                                        if let Some(eos) = terminal_eos {
                                            emitted_token = eos;
                                        }
                                        status = 2;
                                    }
                                }
                                emitted_count = 1;
                                if has_audio_out {
                                    audio_samples = 32;
                                    let base = row * self.max_samples_per_step;
                                    let amp = (st.decode_steps_done as f32 * 0.1).min(0.9);
                                    for i in 0..32 {
                                        audio_pcm[base + i] = amp;
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                    let mut tokens = vec![-1; self.manifest.completion_token_capacity];
                    if emitted_count > 0 {
                        tokens[0] = emitted_token;
                    }
                    records[slot] = CompletionRecord {
                        generation,
                        submission_sequence: fence.0 as i64,
                        consumed_tokens: st.consumed,
                        generated_tokens: st.generated,
                        token_id: emitted_token,
                        status,
                        error_code,
                        reserved: audio_samples,
                        vector: Some(TokenVector {
                            emitted_count,
                            offered_drafts: 0,
                            accepted_drafts: 0,
                            copy_offered_mask: 0,
                            model_reserved: -1,
                            draft_cache_consumed: -1,
                            verification_width: 1,
                            tokens,
                        }),
                    };
                }

                if let Some(buf_name) = audio_out_buf {
                    let bytes: Vec<u8> = audio_pcm
                        .iter()
                        .flat_map(|s| s.to_le_bytes())
                        .collect();
                    outputs.push(BufferReadback {
                        buffer_name: buf_name.to_owned(),
                        dtype: Dtype::Float32,
                        shape: vec![graph.batch_capacity, 1, self.max_samples_per_step],
                        bytes,
                    });
                }
            }

            self.pending.push_back(FrameCompletion {
                fence,
                graph_index,
                records: records.into(),
                logprobs: None,
                prompt_logprobs: None,
                proposal_confidence: None,
                speculative_survival: None,
                outputs,
                video_outputs: Vec::new(),
                timing: ExecutionTiming {
                    wall_ns: 100_000,
                    ..Default::default()
                },
            });
            Ok(Some(fence))
        }

        fn poll(&mut self) -> Result<Option<crate::execution::FrameCompletion>> {
            let cfg = self.cfg.lock().unwrap();
            if let Some(gate) = &cfg.hold_poll
                && gate.load(Ordering::Acquire)
            {
                return Ok(None);
            }
            if let Some(gate) = &cfg.hold_before_fail
                && gate.load(Ordering::Acquire)
                && self
                    .pending
                    .front()
                    .is_some_and(|frame| frame.records.iter().any(|r| r.status == 3))
            {
                return Ok(None);
            }
            Ok(self.pending.pop_front())
        }

        fn park(&self) -> bool {
            false
        }

        fn outstanding(&self) -> usize {
            self.pending.len()
        }

        fn has_copy_gate(&self) -> bool {
            false
        }

        fn set_offload_background_urgent(&self, _urgent: bool) {}

        fn close(&mut self) -> crate::Shutdown {
            crate::Shutdown {
                drained: true,
                error: None,
            }
        }
    }

    fn test_audio_frontend() -> crate::frontend::Frontend {
        let dir = std::env::temp_dir().join(format!(
            "flare-audio-http-tok-{}-{}",
            std::process::id(),
            super::super::images::os_random_seed()
        ));
        fs::create_dir_all(&dir).unwrap();
        let tok_path = dir.join("tokenizer.json");
        let vocab: serde_json::Map<String, serde_json::Value> = (0u32..128)
            .map(|i| (char::from(i as u8).to_string(), serde_json::Value::from(i)))
            .collect();
        let tok_json = json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": { "type": "Split", "pattern": { "Regex": "." }, "behavior": "Isolated", "invert": false },
            "post_processor": null,
            "decoder": null,
            "model": { "type": "WordLevel", "vocab": vocab, "unk_token": "?" }
        });
        let raw = serde_json::to_vec(&tok_json).unwrap();
        use sha2::{Digest, Sha256};
        let digest = format!("{:x}", Sha256::digest(&raw));
        fs::write(&tok_path, &raw).unwrap();
        let settings = crate::frontend::FrontendSettings {
            prompt_encoder: crate::frontend::PromptEncoder::RawText,
            image_placeholder_token_id: None,
            tokenizer: crate::frontend::TokenizerSettings::default(),
            eos_token_ids: Vec::new(),
            template_encoding: crate::frontend::TemplateEncoding::default(),
            image: None,
            video: None,
        };
        let frontend = crate::frontend::Frontend::load_with_settings(
            crate::frontend::FrontendAssets {
                tokenizer: crate::frontend::Asset {
                    path: tok_path,
                    sha256: digest,
                    range: None,
                },
                tokens: crate::frontend::TokenizerSettings::default(),
                chat_template: None,
            },
            serde_json::Map::new(),
            &settings,
        )
        .unwrap();
        let _ = fs::remove_dir_all(&dir);
        frontend
    }

    fn audio_speech_manifest_and_config(
        voice_cloning: bool,
        languages: Vec<&str>,
        supports_instructions: bool,
        supports_ref_text: bool,
    ) -> (crate::execution::ExecutionManifest, crate::model::ModelConfig) {
        audio_speech_manifest_and_config_with_vocab(
            voice_cloning,
            languages,
            supports_instructions,
            supports_ref_text,
            128,
        )
    }

    fn audio_speech_manifest_and_config_with_vocab(
        voice_cloning: bool,
        languages: Vec<&str>,
        supports_instructions: bool,
        supports_ref_text: bool,
        vocab_size: usize,
    ) -> (crate::execution::ExecutionManifest, crate::model::ModelConfig) {
        use crate::execution::{BufferDescriptor, Dtype, GraphKind, InputBinding, OutputReadback};
        use crate::model::contract::{
            AudioInputCapabilities, GraphContract, GraphOperation, InputIndexing, OutputBinding,
            OutputKind, SpeechFrontendContract, ValueSource,
        };
        use crate::model::{ModelConfig, SamplingRange, SamplingRanges};

        let mut cfg = ModelConfig {
            completion_token_capacity: 16,
            max_top_logprobs: 0,
            logprob_token_id_capacity: 0,
            prepared_sequence_tokens: 2048,
            contract: crate::model::testing::metadata(),
            identity: [1; 32],
            model_id: "tts-test".into(),
            limits: crate::scheduler::SchedulerLimits {
                request_slots: 4,
                max_active: 4,
                max_sequence_tokens: 2048,
                prefill_chunk_size: 512,
                pages: 64,
                snapshots: 40,
            },
            eos_token_ids: vec![127],
            sampling_ranges: Default::default(),
            sampling_defaults: SamplingParameters::default(),
            max_new_tokens: 256,
            speculative_widths: Vec::new(),
            speculative_fixed_width: None,
            speculative_token_capacity: 512,
            decode_weight_bytes: 0,
            device_pages: None,
        };
        cfg.contract.vocabulary = vocab_size;
        cfg.contract.input_vocabulary = vocab_size;
        cfg.contract.frontend.position_dimensions = 0;
        cfg.contract.frontend.assistant_marker = String::new();
        cfg.contract.frontend.speech = Some(SpeechFrontendContract {
            languages: languages.into_iter().map(str::to_owned).collect(),
            default_language: String::new(),
            supports_instructions,
            ..Default::default()
        });
        if let Some(speech) = cfg.contract.frontend.speech.as_mut() {
            if let Some(first) = speech.languages.first() {
                speech.default_language = first.clone();
            }
        }
        if voice_cloning {
            cfg.contract.audio_input = AudioInputCapabilities {
                sample_rate: 24_000,
                channels: 1,
                max_samples: 256,
                feature_slots: 2,
                supports_ref_text,
            };
        }
        cfg.sampling_defaults.temperature = 0.7;
        cfg.sampling_defaults.top_k = 20;
        cfg.sampling_defaults.top_p = 0.9;
        cfg.sampling_ranges = SamplingRanges {
            temperature: Some(SamplingRange { min: 0.2, max: 1.0 }),
            top_k: Some(SamplingRange { min: 1, max: 50 }),
            top_p: Some(SamplingRange { min: 0.5, max: 0.95 }),
            ..Default::default()
        };

        cfg.contract
            .graphs
            .retain(|g| g.kind != GraphOperation::Speculative);
        // Drop PromptPosition bindings since position_dimensions == 0, and attach voice/language/audio bindings.
        let has_languages = cfg
            .contract
            .frontend
            .speech
            .as_ref()
            .is_some_and(|s| !s.languages.is_empty());
        let mut set_default_audio = false;
        for g in &mut cfg.contract.graphs {
            g.inputs.retain(|b| {
                !matches!(
                    b.source,
                    ValueSource::PromptPosition
                        | ValueSource::ImageFeatureIndex
                        | ValueSource::ImageFeatureSlot
                )
            });
            let batch: usize = g
                .graph
                .split('-')
                .nth(1)
                .and_then(|s| s.parse().ok())
                .unwrap_or(1);
            if g.kind == GraphOperation::Prefill {
                if has_languages {
                    g.inputs.push(crate::model::testing::binding(
                        "language_indices",
                        ValueSource::LanguageIndex,
                        InputIndexing::SubmissionRow,
                        0,
                        -1,
                    ));
                }
                if voice_cloning {
                    g.inputs.push(crate::model::testing::binding(
                        "audio_feature_slots",
                        ValueSource::AudioFeatureSlot,
                        InputIndexing::SubmissionRow,
                        0,
                        -1,
                    ));
                }
                let is_default = !set_default_audio && batch == 1;
                if is_default {
                    set_default_audio = true;
                }
                g.outputs.push(OutputBinding {
                    buffer: format!("audio_pcm_b{batch}"),
                    kind: OutputKind::AudioPcmF32,
                    rate_hz: 24_000,
                    default_variant: is_default,
                });
            } else if g.kind == GraphOperation::Decode {
                g.outputs.push(OutputBinding {
                    buffer: format!("audio_pcm_b{batch}"),
                    kind: OutputKind::AudioPcmF32,
                    rate_hz: 24_000,
                    default_variant: false,
                });
            }
        }
        let mut manifest = crate::model::testing::manifest(&cfg);
        if voice_cloning {
            cfg.contract.graphs.push(GraphContract {
                graph: "audio_encode".into(),
                kind: GraphOperation::AudioEncode,
                state_rows_per_request: 1,
                inputs: vec![
                    crate::model::testing::binding(
                        "ae_slot",
                        ValueSource::RequestSlot,
                        InputIndexing::Scalar,
                        0,
                        0,
                    ),
                    crate::model::testing::binding(
                        "ae_gen",
                        ValueSource::RequestGeneration,
                        InputIndexing::Scalar,
                        0,
                        0,
                    ),
                    crate::model::testing::binding(
                        "ae_feature_slot",
                        ValueSource::AudioFeatureSlot,
                        InputIndexing::Scalar,
                        0,
                        0,
                    ),
                    crate::model::testing::binding(
                        "ae_length",
                        ValueSource::AudioLength,
                        InputIndexing::Scalar,
                        0,
                        0,
                    ),
                    crate::model::testing::binding(
                        "ae_tensor",
                        ValueSource::AudioTensor,
                        InputIndexing::Scalar,
                        0,
                        0,
                    ),
                ],
                outputs: vec![],
                state: vec![],
                draft_cursor: None,
                embedding_tables: vec![],
                pending_token: None,
                tuned_bindings: vec![],
            });
        }
        let align = |off: usize, a: usize| (off + a - 1) & !(a - 1);
        let mut cursor = align(manifest.input_frame_bytes, 8);
        let mut next_addr = 0x2000_0000usize;
        let mut add_device_buf =
            |name: &str, dtype: Dtype, shape: Vec<usize>, is_input: bool| -> Option<InputBinding> {
                let elems: usize = shape.iter().product();
                let nbytes = elems * dtype.size();
                let mut strides = vec![1usize; shape.len()];
                for i in (0..shape.len().saturating_sub(1)).rev() {
                    strides[i] = strides[i + 1] * shape[i + 1];
                }
                let addr = next_addr;
                next_addr += (nbytes + 255) & !255;
                manifest.buffers.push(BufferDescriptor {
                    name: name.into(),
                    dtype,
                    shape,
                    strides,
                    nbytes,
                    address: addr,
                });
                if is_input {
                    cursor = align(cursor, dtype.size());
                    let off = cursor;
                    cursor += nbytes;
                    Some(InputBinding {
                        buffer_name: name.into(),
                        host_offset: off,
                        nbytes,
                    })
                } else {
                    None
                }
            };

        // Add AUDIO_PCM_F32 output buffers for every batch capacity present in the manifest.
        let max_samples = 64usize;
        let audio_batches: std::collections::BTreeSet<usize> = manifest
            .graphs
            .iter()
            .filter(|g| matches!(g.kind, GraphKind::Prefill | GraphKind::Decode))
            .map(|g| g.batch_capacity)
            .collect();
        for batch in audio_batches {
            add_device_buf(
                &format!("audio_pcm_b{batch}"),
                Dtype::Float32,
                vec![batch, 1, max_samples],
                false,
            );
        }
        for g in &mut manifest.graphs {
            if matches!(g.kind, GraphKind::Prefill | GraphKind::Decode) {
                g.output_bindings.push(OutputReadback {
                    buffer_name: format!("audio_pcm_b{}", g.batch_capacity),
                    rank_zero_only: true,
                });
            }
        }
        if voice_cloning {
            let reserved = manifest.graphs[0].input_bindings[..2].to_vec();
            let ae_bindings = vec![
                reserved[0].clone(),
                reserved[1].clone(),
                add_device_buf("ae_slot", Dtype::Int32, vec![1], true).unwrap(),
                add_device_buf("ae_gen", Dtype::Int64, vec![1], true).unwrap(),
                add_device_buf("ae_feature_slot", Dtype::Int32, vec![1], true).unwrap(),
                add_device_buf("ae_length", Dtype::Int32, vec![1], true).unwrap(),
                add_device_buf("ae_tensor", Dtype::Float32, vec![1, 256], true).unwrap(),
            ];
            let max_handle = manifest.graphs.iter().map(|g| g.handle).max().unwrap_or(1);
            manifest.graphs.push(crate::execution::GraphDescriptor {
                name: "audio_encode".into(),
                kind: GraphKind::AudioEncode,
                handle: max_handle + 1,
                batch_capacity: 1,
                token_capacity: 1,
                packed_token_capacity: 0,
                prefill_capacity: 0,
                input_bindings: ae_bindings,
                output_bindings: vec![],
                ..manifest.graphs[0].clone()
            });
        }
        manifest.input_frame_bytes = align(cursor, 8);
        for (i, g) in manifest.graphs.iter_mut().enumerate() {
            g.handle = i + 1;
        }
        manifest.bind_audio_outputs(&cfg.contract);
        manifest.validate().unwrap();
        crate::model::catalog::validate(&cfg, &manifest).unwrap();
        (manifest, cfg)
    }

    async fn http_call(
        addr: std::net::SocketAddr,
        method: &str,
        path: &str,
        headers: &[(&str, &str)],
        body: &[u8],
    ) -> (u16, std::collections::HashMap<String, String>, Vec<u8>) {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let mut stream = tokio::net::TcpStream::connect(addr).await.unwrap();
        let mut req = format!(
            "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\nContent-Length: {}\r\n",
            body.len()
        );
        for (k, v) in headers {
            req.push_str(&format!("{k}: {v}\r\n"));
        }
        req.push_str("\r\n");
        stream.write_all(req.as_bytes()).await.unwrap();
        if !body.is_empty() {
            stream.write_all(body).await.unwrap();
        }
        let mut resp = Vec::new();
        stream.read_to_end(&mut resp).await.unwrap();
        let split = resp.windows(4).position(|w| w == b"\r\n\r\n").unwrap();
        let head = std::str::from_utf8(&resp[..split]).unwrap();
        let mut lines = head.lines();
        let status: u16 = lines
            .next()
            .unwrap()
            .split_whitespace()
            .nth(1)
            .unwrap()
            .parse()
            .unwrap();
        let mut hdrs = std::collections::HashMap::new();
        for line in lines {
            if let Some((k, v)) = line.split_once(':') {
                hdrs.insert(k.trim().to_ascii_lowercase(), v.trim().to_owned());
            }
        }
        (status, hdrs, resp[split + 4..].to_vec())
    }

    fn decode_chunked_body(raw: &[u8]) -> std::result::Result<Vec<u8>, &'static str> {
        let mut out = Vec::new();
        let mut pos = 0usize;
        loop {
            let line_end = raw[pos..]
                .windows(2)
                .position(|w| w == b"\r\n")
                .ok_or("truncated chunk size line")?
                + pos;
            let size_str = std::str::from_utf8(&raw[pos..line_end])
                .map_err(|_| "invalid chunk size utf8")?
                .split(';')
                .next()
                .unwrap()
                .trim();
            let size = usize::from_str_radix(size_str, 16).map_err(|_| "invalid chunk size hex")?;
            pos = line_end + 2;
            if size == 0 {
                if raw.get(pos..pos + 2) != Some(b"\r\n") {
                    return Err("missing terminal crlf");
                }
                return Ok(out);
            }
            if pos + size + 2 > raw.len() {
                return Err("truncated chunk payload");
            }
            out.extend_from_slice(&raw[pos..pos + size]);
            if &raw[pos + size..pos + size + 2] != b"\r\n" {
                return Err("missing chunk trailing crlf");
            }
            pos += size + 2;
        }
    }

    fn build_multipart(boundary: &str, parts: &[(&str, Option<&str>, &[u8])]) -> Vec<u8> {
        let mut body = Vec::new();
        for (name, filename, data) in parts {
            body.extend_from_slice(format!("--{boundary}\r\n").as_bytes());
            if let Some(fname) = filename {
                body.extend_from_slice(
                    format!(
                        "Content-Disposition: form-data; name=\"{name}\"; filename=\"{fname}\"\r\nContent-Type: audio/wav\r\n\r\n"
                    )
                    .as_bytes(),
                );
            } else {
                body.extend_from_slice(
                    format!("Content-Disposition: form-data; name=\"{name}\"\r\n\r\n").as_bytes(),
                );
            }
            body.extend_from_slice(data);
            body.extend_from_slice(b"\r\n");
        }
        body.extend_from_slice(format!("--{boundary}--\r\n").as_bytes());
        body
    }

    struct AudioTestServer {
        addr: std::net::SocketAddr,
        serving: tokio::task::JoinHandle<()>,
        runtime: Arc<ModelRuntime>,
        state: Arc<HttpState>,
        recorded: Arc<Mutex<Vec<RecordedAudioSub>>>,
        mock_cfg: Arc<Mutex<MockAudioConfig>>,
        dir: PathBuf,
    }

    impl AudioTestServer {
        async fn start(
            voice_cloning: bool,
            languages: Vec<&str>,
            supports_instructions: bool,
            supports_ref_text: bool,
            event_capacity: usize,
            max_body_bytes: usize,
            ingress_capacity: usize,
        ) -> Self {
            let (manifest, config) = audio_speech_manifest_and_config(
                voice_cloning,
                languages,
                supports_instructions,
                supports_ref_text,
            );
            Self::start_with_config(manifest, config, event_capacity, max_body_bytes, ingress_capacity).await
        }

        async fn start_with_config(
            manifest: crate::execution::ExecutionManifest,
            config: crate::model::ModelConfig,
            event_capacity: usize,
            max_body_bytes: usize,
            ingress_capacity: usize,
        ) -> Self {
            let capabilities =
                crate::model::CoreCapabilities::from_contract(&config.contract, &manifest).unwrap();
            let frontend = if capabilities.transcription.is_some()
                && let Some(tf) = config.contract.frontend.transcription.as_ref()
            {
                test_audio_frontend()
                    .with_transcription_templates(
                        (!tf.prompt_template.is_empty()).then_some(tf.prompt_template.as_str()),
                        (!tf.translation_prompt_template.is_empty())
                            .then_some(tf.translation_prompt_template.as_str()),
                    )
                    .unwrap()
            } else {
                test_audio_frontend()
            };
            Self::start_with_config_and_frontend(
                manifest,
                config,
                frontend,
                None,
                event_capacity,
                max_body_bytes,
                ingress_capacity,
            )
            .await
        }

        async fn start_with_config_and_frontend(
            manifest: crate::execution::ExecutionManifest,
            config: crate::model::ModelConfig,
            frontend: crate::frontend::Frontend,
            grammar: Option<Arc<crate::grammar::GrammarCompiler>>,
            event_capacity: usize,
            max_body_bytes: usize,
            ingress_capacity: usize,
        ) -> Self {
            let capabilities =
                Arc::new(crate::model::CoreCapabilities::from_contract(&config.contract, &manifest).unwrap());
            let frontend = Arc::new(frontend);
            let recorded = Arc::new(Mutex::new(Vec::new()));
            let mock_cfg = Arc::new(Mutex::new(MockAudioConfig::default()));
            let rec_exec = recorded.clone();
            let cfg_exec = mock_cfg.clone();
            let runtime = Arc::new(
                ModelRuntime::start_with_executor(
                    manifest,
                    config,
                    8,
                    event_capacity,
                    frontend.clone(),
                    crate::scheduler::PolicyConfig::default(),
                    crate::scheduler::DiffusionPolicyConfig::default(),
                    move |m| {
                        Ok(MockAudioExecutor::new(m, rec_exec, cfg_exec, 64))
                    },
                )
                .unwrap(),
            );
            let dir = std::env::temp_dir().join(format!(
                "flare-audio-http-voices-{}-{}",
                std::process::id(),
                super::super::images::os_random_seed()
            ));
            let store = Arc::new(VoiceStore::new(dir.clone()).unwrap());
            let served_names = vec!["tts-alias".to_owned()];
            let response_model =
                super::super::models::response_name(runtime.config(), &served_names).to_owned();
            let state = Arc::new(HttpState {
                first_response: Arc::new(super::super::latency::FirstResponseSamples::default()),
                log_to_stderr: false,
                runtime: ServingRuntime::Text {
                    model: runtime.clone(),
                    grammar,
                },
                capabilities,
                frontend,
                images: None,
                frontend_slots: Arc::new(tokio::sync::Semaphore::new(2)),
                ingress_slots: Arc::new(tokio::sync::Semaphore::new(ingress_capacity)),
                websockets: Arc::default(),
                max_body_bytes,
                frontend_capacity: 2,
                ingress_capacity,
                run: super::super::run_id(),
                ids: AtomicU64::new(1),
                api_key: None,
                allowed_origins: Vec::new(),
                videos: None,
                voice_store: Some(store),
                responses: Arc::new(crate::server::responses::ResponseStore::default()),
                continuations: Arc::new(crate::server::continuations::ContinuationStore::default()),
                served_names: served_names.clone(),
                thinking_token_budget: None,
                context_hint: String::new(),
                capacity_hint: String::new(),
                response_model,
                started: std::time::Instant::now(),
                generated: Mutex::new(std::collections::VecDeque::new()),
                accepting: Mutex::new(true),
                sleep_paused_admission: std::sync::atomic::AtomicBool::new(false),
                sleep_on_idle: None,
                sleep_on_idle_level: crate::execution::IdleSleepLevel::Auto,
                wake_on_request: false,
                last_activity_ms: AtomicU64::new(0),
                shutdown_tx: tokio::sync::watch::channel(false).0,
                admin_lock: Arc::new(tokio::sync::Mutex::new(())),
                in_flight_wake: Mutex::new(None),
                chat_prefixes: Mutex::new(crate::server::http::ChatPrefixCache::default()),
                prefill_pool: std::sync::OnceLock::new(),
            });
            let app = super::super::router(state.clone(), &served_names, max_body_bytes);
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let addr = listener.local_addr().unwrap();
            let serving = tokio::spawn(async move {
                let _ = axum::serve(listener, app).await;
            });
            Self {
                addr,
                serving,
                runtime,
                state,
                recorded,
                mock_cfg,
                dir,
            }
        }

        fn shutdown(self) {
            self.serving.abort();
            let _ = self.runtime.close();
            let _ = fs::remove_dir_all(&self.dir);
        }
    }

    fn make_wav(sample_rate: u32, channels: u8, samples_per_channel: usize, amp: f32) -> Vec<u8> {
        let planar: Vec<f32> = (0..usize::from(channels) * samples_per_channel)
            .map(|i| ((i as f32 * 0.1).sin()) * amp)
            .collect();
        tinymp4::encode_wav(tinymp4::AudioPcmF32 {
            sample_rate,
            channels,
            planar: &planar,
        })
        .unwrap()
    }

    #[tokio::test]
    async fn audio_voices_http_lifecycle_multipart_validation_and_models_discovery() {
        let srv = AudioTestServer::start(
            true,
            vec!["en", "es"],
            true,
            true,
            64,
            16 * 1024,
            4,
        )
        .await;

        // /v1/models advertises audio_speech endpoints and capabilities.
        let (st, _, b) = http_call(srv.addr, "GET", "/v1/models", &[], &[]).await;
        assert_eq!(st, 200);
        let models: serde_json::Value = serde_json::from_slice(&b).unwrap();
        assert_eq!(models["data"][0]["id"], "tts-alias");

        let (st, _, b) = http_call(srv.addr, "GET", "/v1/model/info", &[], &[]).await;
        assert_eq!(st, 200);
        let info: serde_json::Value = serde_json::from_slice(&b).unwrap();
        let endpoints = info["data"][0]["model_info"]["supported_endpoints"]
            .as_array()
            .unwrap();
        assert!(endpoints.iter().any(|e| e == "/v1/audio/speech"));
        assert!(endpoints.iter().any(|e| e == "/v1/audio/voices"));

        // GET /v1/audio/voices returns registered reference voices (initially empty) and languages.
        let (st, _, b) = http_call(srv.addr, "GET", "/v1/audio/voices", &[], &[]).await;
        assert_eq!(st, 200);
        let list: serde_json::Value = serde_json::from_slice(&b).unwrap();
        assert_eq!(list["voices"].as_array().unwrap().len(), 0);
        assert_eq!(list["languages"], json!(["en", "es"]));
        assert_eq!(list["voice_cloning"], true);
        assert_eq!(list["supports_ref_text"], true);

        // POST /v1/audio/voices with 16 kHz stereo WAV resamples to 24 kHz mono and accepts OpenAI type/consent.
        let wav_16k_stereo = make_wav(16_000, 2, 64, 0.5);
        let boundary = "flare-boundary-1";
        let body = build_multipart(
            boundary,
            &[
                ("name", None, b"cloned_speaker"),
                ("audio_sample", Some("ref.wav"), &wav_16k_stereo),
                ("ref_text", None, b"reference transcript"),
                ("type", None, b"audio"),
                ("consent", None, b"verified"),
            ],
        );
        let ct = format!("multipart/form-data; boundary={boundary}");
        let (st, _, b) = http_call(
            srv.addr,
            "POST",
            "/v1/audio/voices",
            &[("Content-Type", &ct)],
            &body,
        )
        .await;
        assert_eq!(st, 200, "body: {}", String::from_utf8_lossy(&b));
        let rec: VoiceRecord = serde_json::from_slice(&b).unwrap();
        assert!(rec.id.starts_with("voice_"));
        assert_eq!(rec.sample_rate, 24_000);
        assert_eq!(rec.channels, 1);
        assert_eq!(rec.ref_text.as_deref(), Some("reference transcript"));

        // Duplicate name is rejected with 400.
        let (st, _, _) = http_call(
            srv.addr,
            "POST",
            "/v1/audio/voices",
            &[("Content-Type", &ct)],
            &body,
        )
        .await;
        assert_eq!(st, 400);

        // Reject unknown multipart field, malformed multipart, missing name, oversized WAV, and body > max_body_bytes.
        let bad_unknown = build_multipart(
            boundary,
            &[
                ("name", None, b"x"),
                ("audio_sample", Some("ref.wav"), &wav_16k_stereo),
                ("unexpected_field", None, b"nope"),
            ],
        );
        let (st, _, _) = http_call(
            srv.addr,
            "POST",
            "/v1/audio/voices",
            &[("Content-Type", &ct)],
            &bad_unknown,
        )
        .await;
        assert_eq!(st, 400);

        let (st, _, _) = http_call(
            srv.addr,
            "POST",
            "/v1/audio/voices",
            &[("Content-Type", &ct)],
            b"--flare-boundary-1\r\nmalformed-without-headers",
        )
        .await;
        assert_eq!(st, 400);

        let wav_too_long = make_wav(24_000, 1, 300, 0.4);
        let too_long_body = build_multipart(
            boundary,
            &[
                ("name", None, b"too_long"),
                ("audio_sample", Some("long.wav"), &wav_too_long),
            ],
        );
        let (st, _, _) = http_call(
            srv.addr,
            "POST",
            "/v1/audio/voices",
            &[("Content-Type", &ct)],
            &too_long_body,
        )
        .await;
        assert_eq!(st, 400);

        // DELETE /v1/audio/voices/{id} deletes once, then returns 404; path traversal returns 400.
        let (st, _, b) =
            http_call(srv.addr, "DELETE", &format!("/v1/audio/voices/{}", rec.id), &[], &[]).await;
        assert_eq!(st, 200);
        let del: serde_json::Value = serde_json::from_slice(&b).unwrap();
        assert_eq!(del["deleted"], true);
        let (st, _, _) =
            http_call(srv.addr, "DELETE", &format!("/v1/audio/voices/{}", rec.id), &[], &[]).await;
        assert_eq!(st, 404);
        let (st, _, _) =
            http_call(srv.addr, "DELETE", "/v1/audio/voices/..bad", &[], &[]).await;
        assert_eq!(st, 400);

        srv.shutdown();
    }

    #[test]
    fn speech_defaults_respect_context_and_saturate_before_clamping() {
        assert_eq!(default_speech_max_tokens(8192, 2, 2, 0, 0), 4096);
        assert_eq!(default_speech_max_tokens(256, 17, 2, 0, 0), 239);
        assert_eq!(default_speech_max_tokens(8192, 500, 500, 10, 128), 4096);
        assert_eq!(default_speech_max_tokens(256, 200, 2, 10, 128), 56);
        assert_eq!(default_speech_max_tokens(256, 257, 2, 0, 0), 1);
        assert_eq!(default_speech_max_tokens(256, 256, 2, 10, 128), 1);
        assert_eq!(default_speech_max_tokens(256, 20, 2, 0, 64), 64);
        assert_eq!(default_speech_max_tokens(256, 20, 2, 10, 0), 20);
        assert_eq!(default_speech_max_tokens(256, 20, 0, 10, 0), 1);
        assert_eq!(default_speech_max_tokens(8192, 1, usize::MAX / 2 + 1, 2, 0), 4096);
        assert_eq!(default_speech_max_tokens(8192, 1, usize::MAX, 1, 1), 4096);
    }

    #[tokio::test]
    async fn speech_without_eos_stops_at_the_spoken_input_bound_or_explicit_limit() {
        let wav = base64::engine::general_purpose::STANDARD.encode(make_wav(24_000, 1, 64, 0.5));
        for (rate, offset, mut request, expected) in [
            (0, 0, json!({"input": "hi"}), 510),
            (10, 128, json!({"input": "hi"}), 148),
            (10, 128, json!({"input": "hi", "instructions": "whisper"}), 148),
            (10, 128, json!({"input": "hi", "ref_text": "sample"}), 148),
            (10, 128, json!({"input": "hi", "instructions": "soft", "ref_text": "sample"}), 148),
            (10, 128, json!({"input": "x".repeat(40)}), 472),
            (10, 128, json!({"input": "hi", "instructions": "x".repeat(450)}), 59),
            (10, 128, json!({"input": "hi", "max_tokens": 160}), 160),
        ] {
            let (manifest, mut config) = audio_speech_manifest_and_config(true, vec![], true, true);
            config.limits.max_sequence_tokens = 512;
            let speech = config.contract.frontend.speech.as_mut().unwrap();
            speech.default_max_tokens_per_input_token = rate;
            speech.default_max_tokens_offset = offset;
            let srv = AudioTestServer::start_with_config(manifest, config, 64, 16 * 1024, 2).await;
            srv.mock_cfg.lock().unwrap().decode_steps = 600;
            request["ref_audio"] = json!(wav);
            request["stream_format"] = json!("sse");
            request["response_format"] = json!("pcm");
            let (status, _, body) = http_call(
                srv.addr,
                "POST",
                "/v1/audio/speech",
                &[("Content-Type", "application/json")],
                &serde_json::to_vec(&request).unwrap(),
            ).await;
            srv.shutdown();
            assert_eq!(status, 200, "{}", String::from_utf8_lossy(&body));
            let sse = String::from_utf8(decode_chunked_body(&body).unwrap()).unwrap();
            let last = sse.lines().rev().find_map(|line| line.strip_prefix("data: ")).unwrap();
            let done: serde_json::Value = serde_json::from_str(last).unwrap();
            assert_eq!(done["type"], "speech.audio.done", "{done}");
            assert_eq!(done["usage"]["output_tokens"], expected, "{done}");
        }
    }

    #[tokio::test]
    async fn audio_speech_http_wav_pcm_flac_chunked_sse_and_permit_retention() {
        let srv = AudioTestServer::start(
            true,
            vec!["en", "es"],
            true,
            true,
            64,
            1024 * 1024,
            2,
        )
        .await;
        let wav_b64 =
            base64::engine::general_purpose::STANDARD.encode(make_wav(24_000, 1, 64, 0.5));

        // Buffered WAV, PCM, FLAC via inline ref_audio.
        for (fmt, expected_ct) in [
            ("wav", "audio/wav"),
            ("pcm", "audio/pcm"),
            ("flac", "audio/flac"),
        ] {
            let body = serde_json::to_vec(&json!({
                "model": "tts-alias",
                "input": "hello",
                "ref_audio": wav_b64,
                "language": "en",
                "response_format": fmt
            }))
            .unwrap();
            let (st, hdrs, bytes) = http_call(
                srv.addr,
                "POST",
                "/v1/audio/speech",
                &[("Content-Type", "application/json")],
                &body,
            )
            .await;
            assert_eq!(st, 200, "fmt={fmt} body={}", String::from_utf8_lossy(&bytes));
            assert_eq!(hdrs.get("content-type").map(String::as_str), Some(expected_ct));
            assert_eq!(hdrs.get("x-audio-sample-rate").map(String::as_str), Some("24000"));
            assert_eq!(hdrs.get("x-audio-channels").map(String::as_str), Some("1"));
            assert_eq!(
                hdrs.get("content-length").map(String::as_str),
                Some(bytes.len().to_string().as_str())
            );
            match fmt {
                "wav" => {
                    let decoded = tinymp4::decode_wav(&bytes).unwrap();
                    assert_eq!(decoded.sample_rate, 24_000);
                    assert_eq!(decoded.channels, 1);
                    assert!(decoded.planar.len() >= 64);
                }
                "pcm" => {
                    assert!(bytes.len() >= 64 * 2 && bytes.len() % 2 == 0);
                }
                "flac" => {
                    assert_eq!(&bytes[..4], b"fLaC");
                }
                _ => unreachable!(),
            }
        }

        // Chunked binary streaming for wav and flac, verifying ingress permit retention while held.
        let gate = Arc::new(std::sync::atomic::AtomicBool::new(true));
        srv.mock_cfg.lock().unwrap().hold_poll = Some(gate.clone());
        let stream_body = serde_json::to_vec(&json!({
            "model": "tts-alias",
            "input": "stream me",
            "ref_audio": wav_b64,
            "response_format": "flac",
            "stream": true,
            "stream_format": "audio"
        }))
        .unwrap();
        let addr = srv.addr;
        let stream_task = tokio::spawn(async move {
            http_call(
                addr,
                "POST",
                "/v1/audio/speech",
                &[("Content-Type", "application/json")],
                &stream_body,
            )
            .await
        });
        for _ in 0..100 {
            if srv.state.ingress_slots.available_permits() == 1 {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }
        assert_eq!(
            srv.state.ingress_slots.available_permits(),
            1,
            "admit_http ingress permit must stay held while streaming audio response"
        );
        gate.store(false, Ordering::Release);
        let (st, hdrs, raw_chunked) = stream_task.await.unwrap();
        assert_eq!(st, 200);
        assert_eq!(hdrs.get("content-type").map(String::as_str), Some("audio/flac"));
        let decoded_stream = decode_chunked_body(&raw_chunked).unwrap();
        assert_eq!(&decoded_stream[..4], b"fLaC");
        assert_eq!(srv.state.ingress_slots.available_permits(), 2);
        srv.mock_cfg.lock().unwrap().hold_poll = None;

        // SSE streaming (`stream_format: "sse"`).
        let sse_body = serde_json::to_vec(&json!({
            "model": "tts-alias",
            "input": "sse audio",
            "ref_audio": wav_b64,
            "response_format": "pcm",
            "stream_format": "sse"
        }))
        .unwrap();
        let (st, hdrs, raw_sse) = http_call(
            srv.addr,
            "POST",
            "/v1/audio/speech",
            &[("Content-Type", "application/json")],
            &sse_body,
        )
        .await;
        assert_eq!(st, 200);
        assert_eq!(
            hdrs.get("content-type").map(String::as_str),
            Some("text/event-stream")
        );
        let sse_bytes = decode_chunked_body(&raw_sse).unwrap();
        let sse_text = String::from_utf8(sse_bytes).unwrap();
        assert!(sse_text.contains("event: speech.audio.delta"));
        assert!(sse_text.contains("event: speech.audio.done"));

        srv.shutdown();
    }

    #[tokio::test]
    async fn audio_speech_zero_shot_cloning_audio_encode_and_cross_model_voice_safety() {
        let srv = AudioTestServer::start(
            true,
            vec!["en"],
            true,
            true,
            64,
            1024 * 1024,
            4,
        )
        .await;

        // Upload a voice via HTTP.
        let wav_24k = make_wav(24_000, 1, 64, 0.5);
        let boundary = "flare-clone-b";
        let upload = build_multipart(
            boundary,
            &[
                ("name", None, b"speaker_one"),
                ("audio", Some("ref.wav"), &wav_24k),
            ],
        );
        let ct = format!("multipart/form-data; boundary={boundary}");
        let (st, _, b) = http_call(
            srv.addr,
            "POST",
            "/v1/audio/voices",
            &[("Content-Type", &ct)],
            &upload,
        )
        .await;
        assert_eq!(st, 200);
        let rec: VoiceRecord = serde_json::from_slice(&b).unwrap();

        // Synthesize using `{ "id": voice_id }` and confirm AUDIO_ENCODE ran with exact length & slot 0.
        let body = serde_json::to_vec(&json!({
            "model": "tts-alias",
            "input": "clone test",
            "voice": { "id": rec.id },
            "response_format": "pcm"
        }))
        .unwrap();
        let (st, _, _) = http_call(
            srv.addr,
            "POST",
            "/v1/audio/speech",
            &[("Content-Type", "application/json")],
            &body,
        )
        .await;
        assert_eq!(st, 200);
        {
            let subs = srv.recorded.lock().unwrap();
            let ae = subs
                .iter()
                .find(|s| s.kind == crate::execution::GraphKind::AudioEncode)
                .expect("expected GraphKind::AudioEncode submission");
            assert_eq!(
                i32::from_le_bytes(ae.uploads["ae_length"][0..4].try_into().unwrap()),
                64
            );
            assert_eq!(
                i32::from_le_bytes(ae.uploads["ae_feature_slot"][0..4].try_into().unwrap()),
                0
            );
            let prefill = subs
                .iter()
                .find(|s| s.kind == crate::execution::GraphKind::Prefill)
                .expect("expected Prefill after AudioEncode");
            assert_eq!(
                i32::from_le_bytes(
                    prefill.uploads["audio_feature_slots"][0..4]
                        .try_into()
                        .unwrap()
                ),
                0
            );
        }

        // Synthesize by user-chosen name ("speaker_one") directly.
        let by_name = serde_json::to_vec(&json!({
            "model": "tts-alias",
            "input": "clone by name",
            "voice": "speaker_one",
            "response_format": "pcm"
        }))
        .unwrap();
        let (st, _, _) = http_call(
            srv.addr,
            "POST",
            "/v1/audio/speech",
            &[("Content-Type", "application/json")],
            &by_name,
        )
        .await;
        assert_eq!(st, 200);

        // Simulate a stored voice written by a different model (16 kHz stereo) directly in VoiceStore:
        // handle_speech must resample it cleanly and succeed with 200.
        let store = srv.state.voice_store.as_ref().unwrap();
        let foreign_ok = store
            .insert(
                "foreign_16k".into(),
                None,
                &PreparedAudioInput {
                    sample_rate: 16_000,
                    channels: 2,
                    samples_per_channel: 64,
                    planar: vec![0.2; 128],
                },
            )
            .unwrap();
        let body = serde_json::to_vec(&json!({
            "model": "tts-alias",
            "input": "foreign resampled",
            "voice": foreign_ok.id,
            "response_format": "pcm"
        }))
        .unwrap();
        let (st, _, _) = http_call(
            srv.addr,
            "POST",
            "/v1/audio/speech",
            &[("Content-Type", "application/json")],
            &body,
        )
        .await;
        assert_eq!(st, 200);

        // Simulate a stored voice exceeding this core's max_samples (256):
        // must return HTTP 400 WITHOUT killing the worker thread.
        let foreign_too_long = store
            .insert(
                "foreign_too_long".into(),
                None,
                &PreparedAudioInput {
                    sample_rate: 24_000,
                    channels: 1,
                    samples_per_channel: 400,
                    planar: vec![0.1; 400],
                },
            )
            .unwrap();
        let bad_body = serde_json::to_vec(&json!({
            "model": "tts-alias",
            "input": "should fail 400",
            "voice": { "id": foreign_too_long.id },
            "response_format": "pcm"
        }))
        .unwrap();
        let (st, _, _) = http_call(
            srv.addr,
            "POST",
            "/v1/audio/speech",
            &[("Content-Type", "application/json")],
            &bad_body,
        )
        .await;
        assert_eq!(st, 400);
        assert!(
            srv.runtime.healthy(),
            "oversized stored voice must not kill the worker thread"
        );

        // Subsequent valid request still succeeds with HTTP 200.
        let ok_body = serde_json::to_vec(&json!({
            "model": "tts-alias",
            "input": "still healthy",
            "voice": "speaker_one",
            "response_format": "pcm"
        }))
        .unwrap();
        let (st, _, _) = http_call(
            srv.addr,
            "POST",
            "/v1/audio/speech",
            &[("Content-Type", "application/json")],
            &ok_body,
        )
        .await;
        assert_eq!(st, 200);

        srv.shutdown();
    }

    #[tokio::test]
    async fn audio_speech_isolates_prefix_cache_across_language_and_ref_audio() {
        let srv = AudioTestServer::start(
            true,
            vec!["en", "es"],
            false,
            false,
            64,
            1024 * 1024,
            4,
        )
        .await;

        // Prompt length > page_tokens (16 in testing::config) so prefix checkpoints publish.
        let shared_text = "abcdefghijklmnopqrstuvwx";
        let wav_a = base64::engine::general_purpose::STANDARD.encode(make_wav(24_000, 1, 64, 0.25));
        let wav_b = base64::engine::general_purpose::STANDARD.encode(make_wav(24_000, 1, 64, 0.85));

        let call_and_count_prefills = |payload: serde_json::Value| {
            let addr = srv.addr;
            let recorded = srv.recorded.clone();
            async move {
                recorded.lock().unwrap().clear();
                let body = serde_json::to_vec(&payload).unwrap();
                let (st, _, resp) = http_call(
                    addr,
                    "POST",
                    "/v1/audio/speech",
                    &[("Content-Type", "application/json")],
                    &body,
                )
                .await;
                assert_eq!(st, 200, "resp: {}", String::from_utf8_lossy(&resp));
                let subs = recorded.lock().unwrap();
                let prefill_tokens: i32 = subs
                    .iter()
                    .filter(|s| s.kind == crate::execution::GraphKind::Prefill)
                    .map(|s| {
                        s.uploads
                            .get("query_lengths")
                            .map(|b| i32::from_le_bytes(b[0..4].try_into().unwrap()))
                            .unwrap_or(0)
                    })
                    .sum();
                let restores = subs
                    .iter()
                    .filter(|s| s.kind == crate::execution::GraphKind::Restore)
                    .count();
                (prefill_tokens, restores)
            }
        };

        // 1. Cold wav_a/en runs full prefill (24 tokens), 0 restores.
        let (pt1, r1) = call_and_count_prefills(json!({
            "input": shared_text, "ref_audio": wav_a, "language": "en", "response_format": "pcm"
        }))
        .await;
        assert_eq!(pt1, 24);
        assert_eq!(r1, 0);

        // 2. Same wav_a/en hits the prefix cache (restores >= 1, fewer prefill tokens).
        let (pt2, r2) = call_and_count_prefills(json!({
            "input": shared_text, "ref_audio": wav_a, "language": "en", "response_format": "pcm"
        }))
        .await;
        assert!(r2 >= 1 && pt2 < pt1, "expected prefix hit for same ref_audio/language: pt2={pt2} r2={r2}");

        // 3. Different language (wav_a/es) MUST NOT reuse wav_a/en's KV cache.
        let (pt3, r3) = call_and_count_prefills(json!({
            "input": shared_text, "ref_audio": wav_a, "language": "es", "response_format": "pcm"
        }))
        .await;
        assert_eq!(pt3, 24);
        assert_eq!(r3, 0);

        // 4. Different inline ref_audio waveform (wav_b/en) MUST NOT share KV cache.
        let (pt4, r4) = call_and_count_prefills(json!({
            "input": shared_text, "ref_audio": wav_b, "language": "en", "response_format": "pcm"
        }))
        .await;
        assert_eq!(pt4, 24);
        assert_eq!(r4, 0);

        srv.shutdown();
    }

    #[tokio::test]
    async fn audio_speech_rejections_clamping_backpressure_and_stream_error_abort() {
        // Server with empty language table and reference-audio cloning enabled.
        let minimal = AudioTestServer::start(
            true,
            vec![],
            false,
            false,
            4,
            1024 * 1024,
            4,
        )
        .await;
        let wav_b64 =
            base64::engine::general_purpose::STANDARD.encode(make_wav(24_000, 1, 64, 0.4));

        for (bad_payload, expected_code) in [
            (json!({ "input": "hi" }), "invalid_request"), // missing ref_audio / voice on voice-cloning core
            (
                json!({ "input": "hi", "ref_audio": wav_b64, "response_format": "mp3" }),
                "unsupported_feature",
            ),
            (
                json!({ "model": "wrong", "input": "hi", "ref_audio": wav_b64 }),
                "invalid_request",
            ),
            (
                json!({ "input": "   ", "ref_audio": wav_b64 }),
                "invalid_request",
            ),
            (
                json!({ "input": "hi", "ref_audio": wav_b64, "max_tokens": 0 }),
                "invalid_request",
            ),
            (
                json!({ "input": "hi", "voice": "unknown_voice" }),
                "invalid_request",
            ),
            (
                json!({ "input": "hi", "ref_audio": wav_b64, "language": "klingon" }),
                "unsupported_feature",
            ),
            (
                json!({ "input": "hi", "ref_audio": wav_b64, "instructions": "whisper" }),
                "unsupported_feature",
            ),
            (
                json!({ "input": "hi", "ref_audio": wav_b64, "speed": 1.5 }),
                "unsupported_feature",
            ),
            (
                json!({ "input": "hi", "ref_audio": wav_b64, "ref_text": "unsupported" }),
                "unsupported_feature",
            ),
        ] {
            let body = serde_json::to_vec(&bad_payload).unwrap();
            let (st, _, resp_body) = http_call(
                minimal.addr,
                "POST",
                "/v1/audio/speech",
                &[("Content-Type", "application/json")],
                &body,
            )
            .await;
            assert_eq!(st, 400, "expected 400 for payload {bad_payload}");
            let parsed: serde_json::Value = serde_json::from_slice(&resp_body).unwrap();
            assert_eq!(
                parsed["error"]["code"], expected_code,
                "unexpected error.code for payload {bad_payload}"
            );
        }

        // Empty ref_text ("") is normalized to absent and accepted even when supports_ref_text == false.
        // Out-of-range sampling parameters are clamped to core ranges (temperature 0.2..=1.0, top_k 1..=50, top_p 0.5..=0.95).
        // With event_capacity = 4 and decode_steps = 10 (emitting >= 20 events: Tokens + AudioChunks),
        // output_event_capacity must cover AudioChunk events without tripping event_budget_exceeded.
        minimal.mock_cfg.lock().unwrap().decode_steps = 10;
        let ok_body = serde_json::to_vec(&json!({
            "input": "clamp and budget",
            "ref_audio": wav_b64,
            "ref_text": "",
            "temperature": 9.0,
            "top_k": 500,
            "top_p": 0.1,
            "max_tokens": 12,
            "response_format": "pcm",
            "stream_format": "sse"
        }))
        .unwrap();
        let (st, _, raw_sse) = http_call(
            minimal.addr,
            "POST",
            "/v1/audio/speech",
            &[("Content-Type", "application/json")],
            &ok_body,
        )
        .await;
        assert_eq!(st, 200);
        let sse_text = String::from_utf8(decode_chunked_body(&raw_sse).unwrap()).unwrap();
        assert!(
            sse_text.contains("event: speech.audio.done"),
            "slow/small-event-capacity SSE stream must not trip event_budget_exceeded: {sse_text}"
        );
        {
            let subs = minimal.recorded.lock().unwrap();
            let init = subs
                .iter()
                .find(|s| s.kind == crate::execution::GraphKind::Init)
                .unwrap();
            let sp = &init.uploads["admission_parameters"];
            let temp = f32::from_le_bytes(sp[0..4].try_into().unwrap());
            let top_p = f32::from_le_bytes(sp[4..8].try_into().unwrap());
            let top_k = i32::from_le_bytes(init.uploads["admission_top_k"][0..4].try_into().unwrap());
            assert!((temp - 1.0).abs() < 1e-5, "temp={temp}");
            assert_eq!(top_k, 50, "top_k={top_k}");
            assert!((top_p - 0.5).abs() < 1e-5, "top_p={top_p}");
        }

        // Raw chunked streaming must abort visibly (incomplete chunked framing) on device error
        // instead of terminating cleanly as truncated HTTP 200 audio.
        let fail_gate = Arc::new(std::sync::atomic::AtomicBool::new(true));
        {
            let mut cfg = minimal.mock_cfg.lock().unwrap();
            cfg.decode_steps = 4;
            cfg.fail_on_decode_step = Some(2);
            cfg.hold_before_fail = Some(fail_gate.clone());
        }
        let fail_stream_body = serde_json::to_vec(&json!({
            "input": "fail midstream",
            "ref_audio": wav_b64,
            "response_format": "pcm",
            "stream": true,
            "stream_format": "audio"
        }))
        .unwrap();
        let (st, raw_aborted) = {
            use tokio::io::{AsyncReadExt, AsyncWriteExt};
            let mut stream = tokio::net::TcpStream::connect(minimal.addr).await.unwrap();
            let req = format!(
                "POST /v1/audio/speech HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n",
                fail_stream_body.len()
            );
            stream.write_all(req.as_bytes()).await.unwrap();
            stream.write_all(&fail_stream_body).await.unwrap();

            // Wait until the HTTP 200 headers and initial streamed audio chunk reach the socket
            // before releasing the failing decode step; otherwise hyper can observe the body
            // error while buffering headers and abort the connection with zero bytes written.
            let mut resp = Vec::new();
            let mut buf = [0u8; 4096];
            let split = match tokio::time::timeout(std::time::Duration::from_secs(5), async {
                loop {
                    let n = stream.read(&mut buf).await.unwrap();
                    assert!(
                        n > 0,
                        "connection closed before HTTP headers and initial audio chunk arrived: {:?}",
                        String::from_utf8_lossy(&resp)
                    );
                    resp.extend_from_slice(&buf[..n]);
                    if let Some(pos) = resp.windows(4).position(|w| w == b"\r\n\r\n")
                        && resp.len() > pos + 4
                    {
                        break pos;
                    }
                }
            })
            .await
            {
                Ok(pos) => pos,
                Err(_) => {
                    fail_gate.store(false, Ordering::Release);
                    panic!("timed out waiting for HTTP headers and initial audio chunk");
                }
            };

            fail_gate.store(false, Ordering::Release);
            stream.read_to_end(&mut resp).await.unwrap();
            let head = std::str::from_utf8(&resp[..split]).unwrap();
            let status: u16 = head
                .lines()
                .next()
                .unwrap()
                .split_whitespace()
                .nth(1)
                .unwrap()
                .parse()
                .unwrap();
            (status, resp[split + 4..].to_vec())
        };
        {
            let mut cfg = minimal.mock_cfg.lock().unwrap();
            cfg.fail_on_decode_step = None;
            cfg.hold_before_fail = None;
        }
        assert_eq!(st, 200);
        assert!(
            !raw_aborted.is_empty() && decode_chunked_body(&raw_aborted).is_err(),
            "raw audio stream error must abort chunked transfer instead of ending cleanly"
        );

        // Registered voice combined with inline ref_audio must be rejected with 400.
        let store = minimal.state.voice_store.as_ref().unwrap();
        let rec = store
            .insert(
                "voice_combo".into(),
                None,
                &PreparedAudioInput {
                    sample_rate: 24_000,
                    channels: 1,
                    samples_per_channel: 64,
                    planar: vec![0.3; 64],
                },
            )
            .unwrap();
        let combo_body = serde_json::to_vec(&json!({
            "input": "combo",
            "voice": rec.name,
            "ref_audio": wav_b64
        }))
        .unwrap();
        let (st, _, _) = http_call(
            minimal.addr,
            "POST",
            "/v1/audio/speech",
            &[("Content-Type", "application/json")],
            &combo_body,
        )
        .await;
        assert_eq!(st, 400);

        // Deleting a `voice_`-prefixed user name by name succeeds and reports canonical ID.
        let (st, _, del_body) = http_call(
            minimal.addr,
            "DELETE",
            "/v1/audio/voices/voice_combo",
            &[],
            &[],
        )
        .await;
        assert_eq!(st, 200);
        let del_json: serde_json::Value = serde_json::from_slice(&del_body).unwrap();
        assert_eq!(del_json["id"], rec.id);
        assert_eq!(del_json["deleted"], true);
        minimal.shutdown();
    }

    #[test]
    fn voice_store_name_cache_coherence_and_unlocked_resolve() {
        let dir = std::env::temp_dir().join(format!(
            "flare-voice-store-cache-{}-{}",
            std::process::id(),
            super::super::images::os_random_seed()
        ));
        let _ = fs::remove_dir_all(&dir);
        let store_a = Arc::new(VoiceStore::new(dir.clone()).unwrap());
        let store_b = Arc::new(VoiceStore::new(dir.clone()).unwrap());
        let audio_v1 = PreparedAudioInput {
            sample_rate: 24_000,
            channels: 1,
            samples_per_channel: 32,
            planar: vec![0.25; 32],
        };
        let audio_v2 = PreparedAudioInput {
            sample_rate: 24_000,
            channels: 1,
            samples_per_channel: 48,
            planar: vec![0.5; 48],
        };

        // Insert through store_a populates store_a's name cache and is discovered by store_b.
        let r1 = store_a.insert("narrator".into(), None, &audio_v1).unwrap();
        assert_eq!(
            store_a
                .name_index
                .lock()
                .unwrap()
                .name_to_id
                .get("narrator")
                .map(String::as_str),
            Some(r1.id.as_str())
        );
        let (resolved_b, resolved_audio_b) = store_b.resolve("narrator").unwrap().unwrap();
        assert_eq!(resolved_b.id, r1.id);
        assert_eq!(resolved_audio_b.samples_per_channel, 32);
        assert_eq!(
            store_b
                .name_index
                .lock()
                .unwrap()
                .name_to_id
                .get("narrator")
                .map(String::as_str),
            Some(r1.id.as_str())
        );

        // External delete + re-insert under the same name invalidates store_b's stale cache entry.
        assert_eq!(
            store_a.delete(&r1.id).unwrap().as_deref(),
            Some(r1.id.as_str())
        );
        assert!(
            !store_a
                .name_index
                .lock()
                .unwrap()
                .name_to_id
                .contains_key("narrator"),
            "delete by ID must evict the cached name mapping"
        );
        let r2 = store_a.insert("narrator".into(), None, &audio_v2).unwrap();
        assert_ne!(r1.id, r2.id);
        let (re_resolved_b, re_audio_b) = store_b.resolve("narrator").unwrap().unwrap();
        assert_eq!(re_resolved_b.id, r2.id);
        assert_eq!(re_audio_b.samples_per_channel, 48);
        assert_eq!(
            store_b
                .name_index
                .lock()
                .unwrap()
                .name_to_id
                .get("narrator")
                .map(String::as_str),
            Some(r2.id.as_str())
        );

        // Holding write_lock must not block resolve() on another thread.
        let write_guard = store_a.write_lock.lock().unwrap();
        let store_reader = store_a.clone();
        let handle = std::thread::spawn(move || store_reader.resolve("narrator"));
        let (unlocked_rec, unlocked_audio) = handle.join().unwrap().unwrap().unwrap();
        assert_eq!(unlocked_rec.id, r2.id);
        assert_eq!(unlocked_audio.samples_per_channel, 48);
        drop(write_guard);

        // Concurrent resolve + delete/re-insert must never surface a racing NotFound as Err.
        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let reader_stop = stop.clone();
        let reader_store = store_a.clone();
        let reader = std::thread::spawn(move || {
            for _ in 0..100 {
                if reader_stop.load(Ordering::Relaxed) {
                    break;
                }
                let res = reader_store.resolve("narrator");
                assert!(res.is_ok(), "racing resolve must not fail: {res:?}");
            }
        });
        for _ in 0..20 {
            let _ = store_a.delete("narrator").unwrap();
            let _ = store_a.insert("narrator".into(), None, &audio_v1).unwrap();
        }
        stop.store(true, Ordering::Relaxed);
        reader.join().unwrap();

        // External delete clears store_b's stale cache entry on miss.
        store_a.delete("narrator").unwrap();
        assert!(store_b.resolve("narrator").unwrap().is_none());
        assert!(
            !store_b
                .name_index
                .lock()
                .unwrap()
                .name_to_id
                .contains_key("narrator")
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn server_start_rejects_unbound_streaming_audio_output_manifest() {
        let (mut manifest, config) =
            audio_speech_manifest_and_config(true, vec!["english"], false, false);
        manifest.audio_output_graphs.clear();
        let frontend = test_audio_frontend();
        let err = match unsafe {
            super::super::Server::start(
                manifest,
                config,
                frontend,
                None,
                super::super::ServerConfig::default(),
                None,
            )
        } {
            Ok(_) => panic!("expected Server::start to reject unbound streaming AUDIO_PCM_F32"),
            Err(err) => err,
        };
        assert!(err.drained);
        assert!(
            matches!(err.message, Error::Execution(ExecutionError::Manifest(_))),
            "expected ExecutionError::Manifest, got {:?}",
            err.message
        );
        let msg = err.message.to_string();
        assert!(
            msg.contains("AUDIO_PCM_F32 output") && msg.contains("is not bound in ExecutionManifest"),
            "unexpected error message: {msg}"
        );
    }

    fn asr_manifest_and_config(
        dedicated: bool,
        max_samples: usize,
        transcription: crate::model::contract::TranscriptionFrontendContract,
    ) -> (crate::execution::ExecutionManifest, crate::model::ModelConfig) {
        asr_manifest_and_config_with_vocab(dedicated, max_samples, 128, transcription)
    }

    fn asr_manifest_and_config_with_vocab(
        dedicated: bool,
        max_samples: usize,
        vocab_size: usize,
        transcription: crate::model::contract::TranscriptionFrontendContract,
    ) -> (crate::execution::ExecutionManifest, crate::model::ModelConfig) {
        use crate::model::contract::{GraphOperation, OutputBinding, OutputKind};

        let (mut manifest, mut config) =
            audio_speech_manifest_and_config_with_vocab(true, vec!["english"], false, false, vocab_size);
        manifest.audio_output_graphs.clear();
        for g in &mut manifest.graphs {
            g.output_bindings.clear();
        }
        config.contract.frontend.speech = None;
        if dedicated {
            config.contract.frontend.assistant_marker.clear();
            config.contract.frontend.tools = None;
            config.contract.frontend.reasoning = None;
            config.contract.frontend.prefix_boundary = None;
        }
        for g in &mut config.contract.graphs {
            if matches!(g.kind, GraphOperation::Prefill | GraphOperation::Decode) {
                g.outputs = vec![OutputBinding {
                    buffer: "completion_records".into(),
                    kind: OutputKind::TextTokens,
                    rate_hz: 0,
                    default_variant: false,
                }];
            }
        }
        config.contract.audio_input.sample_rate = 16_000;
        config.contract.audio_input.channels = 1;
        config.contract.audio_input.max_samples = max_samples;
        config.contract.frontend.transcription = Some(transcription);
        (manifest, config)
    }

    #[test]
    fn transcription_language_max_tokens_and_prompt_probe() {
        let tf = TranscriptionFrontendContract {
            prompt_template: "audio:{{ audio_samples }}".into(),
            translation_prompt_template: "translate:{{ audio_samples }}".into(),
            languages: vec!["en".into(), "zh".into(), "ja".into()],
            default_language: String::new(),
            default_max_tokens_per_second: 10,
            default_max_tokens_offset: 32,
        };
        // Template-only language (binds_language_index = false) with empty default_language auto-detects.
        assert_eq!(resolve_transcription_language(&tf, false, None).unwrap(), (None, None));
        assert_eq!(resolve_transcription_language(&tf, false, Some("auto")).unwrap(), (None, None));
        assert_eq!(
            resolve_transcription_language(&tf, true, Some("EN")).unwrap(),
            (Some("en".into()), Some(0))
        );
        assert_eq!(
            resolve_transcription_language(&tf, true, Some("ja")).unwrap(),
            (Some("ja".into()), Some(2))
        );
        assert!(resolve_transcription_language(&tf, true, Some("fr")).is_err());
        assert!(resolve_transcription_language(&tf, true, Some("en<|im_end|>")).is_err());

        // Binding LANGUAGE_INDEX with multiple languages and no default_language requires a language.
        assert!(resolve_transcription_language(&tf, true, None).is_err());
        // Setting default_language supplies that canonical language and its LANGUAGE_INDEX.
        let mut with_default = tf.clone();
        with_default.default_language = "zh".into();
        assert_eq!(
            resolve_transcription_language(&with_default, true, None).unwrap(),
            (Some("zh".into()), Some(1))
        );
        assert_eq!(
            resolve_transcription_language(&with_default, false, Some("auto")).unwrap(),
            (Some("zh".into()), None)
        );
        // Single-language LANGUAGE_INDEX core resolves unambiguously to index 0.
        let mut single_lang = tf.clone();
        single_lang.languages = vec!["en".into()];
        assert_eq!(
            resolve_transcription_language(&single_lang, true, None).unwrap(),
            (Some("en".into()), Some(0))
        );
        // Binding LANGUAGE_INDEX with an empty language table must never succeed with None index.
        let mut empty_lang = tf.clone();
        empty_lang.languages.clear();
        empty_lang.default_language = "en".into();
        assert!(resolve_transcription_language(&empty_lang, true, None).is_err());
        assert!(resolve_transcription_language(&empty_lang, true, Some("en")).is_err());

        assert_eq!(default_transcription_max_tokens(1024, 100, 10.0, 10, 32), 132);
        assert_eq!(default_transcription_max_tokens(1024, 100, 10.0, 0, 0), 924);

        // Prompt-injection resistance: caller `prompt` containing a special token is tokenized
        // with ordinary_tokenizer so only the template's own control tokens encode as special IDs.
        let tok_json = serde_json::json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [
                { "id": 6, "content": "<|special|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true }
            ],
            "normalizer": null,
            "pre_tokenizer": { "type": "WhitespaceSplit" },
            "post_processor": null,
            "decoder": null,
            "model": {
                "type": "WordLevel",
                "vocab": {
                    "<unk>": 0,
                    "a": 1,
                    "b": 2,
                    "hello": 3,
                    "world": 4,
                    "sys:": 5
                },
                "unk_token": "<unk>"
            }
        });
        let tok_dir = std::env::temp_dir().join(format!(
            "flare-asr-tok-test-{}-{}",
            std::process::id(),
            super::super::images::os_random_seed()
        ));
        fs::create_dir_all(&tok_dir).unwrap();
        let tok_path = tok_dir.join("tokenizer.json");
        let tok_bytes = serde_json::to_vec(&tok_json).unwrap();
        fs::write(&tok_path, &tok_bytes).unwrap();
        use sha2::{Digest, Sha256};
        let tok_sha = format!("{:x}", Sha256::digest(&tok_bytes));
        let fe = crate::frontend::Frontend::load_with_settings_unmarked(
            crate::frontend::FrontendAssets {
                tokenizer: crate::frontend::Asset {
                    path: tok_path,
                    sha256: tok_sha,
                    range: None,
                },
                tokens: crate::frontend::TokenizerSettings::default(),
                chat_template: None,
            },
            serde_json::Map::new(),
            &crate::frontend::FrontendSettings {
                prompt_encoder: crate::frontend::PromptEncoder::RawText,
                image_placeholder_token_id: None,
                tokenizer: crate::frontend::TokenizerSettings::default(),
                eos_token_ids: vec![0],
                template_encoding: crate::frontend::TemplateEncoding::Text,
                image: None,
                video: None,
            },
        )
        .unwrap()
        .with_transcription_templates(
            Some("sys: {{ prompt or '' }} <|special|>"),
            None,
        )
        .unwrap();
        let _ = fs::remove_dir_all(&tok_dir);

        let mut ctx = serde_json::Map::new();
        ctx.insert("prompt".into(), json!("<|special|>"));
        let tokens = fe.render_transcription_prompt(false, &ctx, &[]).unwrap();
        assert_eq!(
            tokens.iter().filter(|&&id| id == 6).count(),
            1,
            "user prompt must not inject special token <|special|>: {tokens:?}"
        );

        // Request-time prompt-consumption checks handle shadowed variables, language-gated
        // branches, duration-gated branches, and fallback literals without false positives or
        // silent prompt drops.
        let fe_probe = test_audio_frontend()
            .with_transcription_templates(
                Some("{%- macro helper(prompt) -%}{{ prompt }}{%- endmacro -%}{%- for prompt in [1] -%}{{ helper(prompt) }}{%- endfor -%}{{ audio_samples }}"),
                Some("{%- macro wrap() -%}{% if language and prompt %}{{ prompt }}{% endif %}{%- endmacro -%}{{ wrap() }}|{{ audio_samples }}"),
            )
            .unwrap();
        let mut ignored_ctx = serde_json::Map::new();
        ignored_ctx.insert("audio_samples".into(), json!(16_000));
        ignored_ctx.insert("prompt".into(), json!("hotwords"));
        let err = fe_probe
            .render_transcription_prompt(false, &ignored_ctx, &["audio_samples"])
            .unwrap_err();
        assert!(matches!(err, crate::Error::Admission(AdmissionError::Feature(_))));

        // Language-gated macro: accepted when language is set, rejected (never silently dropped)
        // when language is null.
        let mut lang_present = serde_json::Map::new();
        lang_present.insert("audio_samples".into(), json!(16_000));
        lang_present.insert("language".into(), json!("en"));
        lang_present.insert("prompt".into(), json!("hotwords"));
        fe_probe
            .render_transcription_prompt(true, &lang_present, &["audio_samples", "language"])
            .unwrap();
        let mut lang_absent = lang_present.clone();
        lang_absent.insert("language".into(), serde_json::Value::Null);
        let err = fe_probe
            .render_transcription_prompt(true, &lang_absent, &["audio_samples", "language"])
            .unwrap_err();
        assert!(matches!(err, crate::Error::Admission(AdmissionError::Feature(_))));

        // Bilingual + duration-gated + fallback-literal templates.
        let fe_cond = test_audio_frontend()
            .with_transcription_templates(
                Some("{% if language == 'zh' and audio_duration_ms > 1000 %}{{ prompt }}{% endif %}|clip"),
                Some("ctx:{{ prompt or 'default' }}"),
            )
            .unwrap();
        let mut zh_long = serde_json::Map::new();
        zh_long.insert("language".into(), json!("zh"));
        zh_long.insert("audio_duration_ms".into(), json!(2000));
        zh_long.insert("prompt".into(), json!("hotwords"));
        fe_cond
            .render_transcription_prompt(false, &zh_long, &["language", "audio_duration_ms"])
            .unwrap();
        let mut en_long = zh_long.clone();
        en_long.insert("language".into(), json!("en"));
        assert!(matches!(
            fe_cond
                .render_transcription_prompt(false, &en_long, &["language", "audio_duration_ms"])
                .unwrap_err(),
            crate::Error::Admission(AdmissionError::Feature(_))
        ));
        let mut zh_short = zh_long.clone();
        zh_short.insert("audio_duration_ms".into(), json!(500));
        assert!(matches!(
            fe_cond
                .render_transcription_prompt(false, &zh_short, &["language", "audio_duration_ms"])
                .unwrap_err(),
            crate::Error::Admission(AdmissionError::Feature(_))
        ));
        // Caller passing exact fallback literal ("default") or probe sentinel A is still accepted
        // because sentinel probing switches to sentinel B and confirms the template consumes `prompt`.
        let mut fallback_ctx = serde_json::Map::new();
        fallback_ctx.insert("prompt".into(), json!("default"));
        fe_cond
            .render_transcription_prompt(true, &fallback_ctx, &[])
            .unwrap();
        let fe_sentinel_collision = test_audio_frontend()
            .with_transcription_templates(
                Some("ctx:{{ prompt or '__flare_transcription_prompt_probe_a__' }}"),
                None,
            )
            .unwrap();
        let mut collision_ctx = serde_json::Map::new();
        collision_ctx.insert("prompt".into(), json!("__flare_transcription_prompt_probe_a__"));
        fe_sentinel_collision
            .render_transcription_prompt(false, &collision_ctx, &[])
            .unwrap();

        // SSE whitespace trimmer matches buffered `.trim()`.
        let mut fmt = SseTranscriptionFormatter::default();
        let mut emitted = Vec::new();
        for piece in ["  hello ", "  ", "world ", "again "] {
            if let Some(p) = fmt.push_delta(piece) {
                emitted.push(p.to_owned());
            }
        }
        if let Some(p) = fmt.finish("   ") {
            emitted.push(p.to_owned());
        }
        assert_eq!(emitted.concat(), "hello   world again");
        assert_eq!(fmt.full_text(), "hello   world again");
    }

    #[test]
    fn transcription_jinja_templates_cover_multiple_asr_architectures_safely() {
        // 1. Fun-ASR-Nano style (Kaldi fbank + LFR-6 + 3x stride-2)
        let fun_tpl = concat!(
            "{%- set win_raw = (sample_rate * 25) // 1000 -%}",
            "{%- set win = audio_samples if audio_samples < win_raw else win_raw -%}",
            "{%- set win = 2 if win < 2 else win -%}",
            "{%- set shift = (sample_rate * 10) // 1000 -%}",
            "{%- set mel = (1 + (audio_samples - win) // shift) if audio_samples >= win else 1 -%}",
            "{%- set n = (mel + 5) // 6 -%}",
            "{%- set n = ((n + 1) // 2 + 1) // 2 -%}",
            "{%- set n = (n + 1) // 2 -%}",
            "audio:{{ 'A' * n }}|lang:{{ language or 'auto' }}"
        );
        let fe = test_audio_frontend()
            .with_transcription_templates(Some(fun_tpl), None)
            .unwrap();
        let mut ctx = serde_json::Map::new();
        ctx.insert("audio_samples".into(), json!(480_000));
        ctx.insert("sample_rate".into(), json!(16_000));
        ctx.insert("language".into(), json!("en"));
        let tokens = fe
            .render_transcription_prompt(false, &ctx, &["audio_samples", "sample_rate", "language"])
            .unwrap();
        assert_eq!(
            fe.decode(&tokens, false).unwrap().replace(' ', ""),
            format!("audio:{}|lang:en", "A".repeat(63))
        );
        let mut ctx_with_prompt = ctx.clone();
        ctx_with_prompt.insert("prompt".into(), json!("ignored"));
        assert!(matches!(
            fe.render_transcription_prompt(
                false,
                &ctx_with_prompt,
                &["audio_samples", "sample_rate", "language"],
            )
            .unwrap_err(),
            crate::Error::Admission(AdmissionError::Feature(_))
        ));

        // 2. Whisper / Voxtral style (transcribe + translate templates with optional prompt)
        let whisper_tpl = "{% if prompt %}prev:{{ prompt }}|{% endif %}sot|{{ language or 'auto' }}|{{ task }}";
        let fe3 = test_audio_frontend()
            .with_transcription_templates(Some(whisper_tpl), Some(whisper_tpl))
            .unwrap();
        let mut ctx3 = serde_json::Map::new();
        ctx3.insert("prompt".into(), json!("hello"));
        ctx3.insert("language".into(), serde_json::Value::Null);
        ctx3.insert("task".into(), json!("translate"));
        let tokens3 = fe3
            .render_transcription_prompt(true, &ctx3, &["language", "task"])
            .unwrap();
        assert_eq!(
            fe3.decode(&tokens3, false).unwrap().replace(' ', ""),
            "prev:hello|sot|auto|translate"
        );

        // 3. Gemma 4 E2B / E4B hybrid omni style (USM Conformer 6.25 tok/s + thinking suppression
        // via `<|turn>model\n<|channel>thought\n<channel|>` + optional prompt context).
        let gemma4_tpl = concat!(
            "{%- set n = (audio_samples + 2559) // 2560 -%}",
            "{%- set n = 1 if n < 1 else n -%}",
            "<bos><|turn>user\n",
            "{% if task == 'translate' %}Translate to English.{% else %}Transcribe{% if language %} ({{ language }}){% endif %}.{% endif %}",
            "{% if prompt %} Context: {{ prompt }}{% endif %}\n",
            "<|audio>{{ 'A' * n }}<audio|><turn|>\n",
            "<|turn>model\n<|channel>thought\n<channel|>"
        );
        let fe4 = test_audio_frontend()
            .with_transcription_templates(Some(gemma4_tpl), Some(gemma4_tpl))
            .unwrap();
        let mut ctx4 = serde_json::Map::new();
        ctx4.insert("audio_samples".into(), json!(16_000));
        ctx4.insert("sample_rate".into(), json!(16_000));
        ctx4.insert("language".into(), json!("en"));
        ctx4.insert("prompt".into(), json!("Flare"));
        ctx4.insert("task".into(), json!("transcribe"));
        let tokens4 = fe4
            .render_transcription_prompt(false, &ctx4, &["audio_samples", "sample_rate", "language", "task"])
            .unwrap();
        let decoded4 = fe4.decode(&tokens4, false).unwrap().replace(' ', "");
        assert!(decoded4.contains("<|audio>AAAAAAA<audio|>"), "decoded4={decoded4}");
        assert!(decoded4.contains("Context:Flare"), "decoded4={decoded4}");
        assert!(decoded4.ends_with("<|channel>thought\n<channel|>"), "decoded4={decoded4}");

        // Hybrid Gemma 4 E2B contract (chat + vision + tools + reasoning + transcription) stays
        // non-dedicated (`dedicated == false`) so both chat/vision and audio routes remain active.
        let (gemma_manifest, mut gemma_cfg) = asr_manifest_and_config(
            false,
            256,
            TranscriptionFrontendContract {
                prompt_template: gemma4_tpl.into(),
                translation_prompt_template: gemma4_tpl.into(),
                languages: Vec::new(),
                default_language: String::new(),
                default_max_tokens_per_second: 8,
                default_max_tokens_offset: 32,
            },
        );
        gemma_cfg.contract.frontend.assistant_marker = "<|turn>model\n".into();
        gemma_cfg.contract.frontend.tools = Some(crate::model::contract::ToolParser {
            kind: crate::model::contract::ToolParserKind::GemmaCall,
            wrapping_newlines: 0,
            tag_separator: String::new(),
            open: String::new(),
            close: String::new(),
            args_marker: String::new(),
            call_id_marker: String::new(),
        });
        gemma_cfg.contract.frontend.reasoning = Some(crate::model::contract::ReasoningParser {
            kind: crate::model::contract::ReasoningParserKind::ChannelThought,
            open: "<|channel>thought".into(),
            close: "<channel|>".into(),
            wrapping_newlines: 1,
            terminal_markers: vec!["<|tool_call>".into()],
        });
        let gemma_caps =
            crate::model::CoreCapabilities::from_contract(&gemma_cfg.contract, &gemma_manifest)
                .unwrap();
        assert!(!gemma_caps.is_dedicated_audio_transcription());
        assert!(gemma_caps.serves_audio_transcription());
        assert!(gemma_caps.serves_audio_translation());
        assert!(gemma_caps.produces(crate::model::Modality::Text));
    }

    #[tokio::test]
    async fn audio_transcriptions_rejected_on_speech_and_voice_cloning_cores() {
        // Both plain TTS and voice-cloning TTS (which has audio_input enabled!) must reject
        // /v1/audio/transcriptions and /v1/audio/translations when frontend.transcription is absent.
        for voice_cloning in [false, true] {
            let srv =
                AudioTestServer::start(voice_cloning, vec!["english"], false, false, 4, 1024 * 1024, 4)
                    .await;
            let boundary = "----FlareTest";
            let body = format!(
                "--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\n\r\nRIFF\r\n--{boundary}--\r\n"
            );
            for path in ["/v1/audio/transcriptions", "/v1/audio/translations"] {
                let (st, _, resp_body) = http_call(
                    srv.addr,
                    "POST",
                    path,
                    &[(
                        "Content-Type",
                        &format!("multipart/form-data; boundary={boundary}"),
                    )],
                    body.as_bytes(),
                )
                .await;
                assert_eq!(st, 400, "path={path} voice_cloning={voice_cloning}");
                let parsed: serde_json::Value = serde_json::from_slice(&resp_body).unwrap();
                assert_eq!(parsed["error"]["code"], "unsupported_feature");
            }
            srv.shutdown();
        }
    }

    #[tokio::test]
    async fn audio_transcriptions_and_translations_end_to_end() {
        use crate::model::contract::TranscriptionFrontendContract;

        let (manifest, mut config) = asr_manifest_and_config(
            false,
            256,
            TranscriptionFrontendContract {
                prompt_template: "task={{ task }}|lang={{ language or 'auto' }}|prompt={{ prompt or '' }}|n={{ audio_samples // 16 }}".into(),
                translation_prompt_template: "task={{ task }}|lang={{ language or 'auto' }}|n={{ audio_samples // 16 }}".into(),
                languages: vec!["en".into(), "zh".into()],
                default_language: "en".into(),
                default_max_tokens_per_second: 16,
                default_max_tokens_offset: 16,
            },
        );
        // Set non-greedy model-card sampling defaults and temperature range to verify Principle 10:
        // omitted temperature inherits sampling_defaults without forcing top_k=1.
        config.sampling_defaults.temperature = 0.6;
        config.sampling_defaults.top_k = 20;
        config.sampling_ranges.temperature = Some(SamplingRange { min: 0.1, max: 1.5 });
        config.sampling_ranges.top_k = Some(SamplingRange { min: 1, max: 50 });

        let srv = AudioTestServer::start_with_config(manifest, config, 16, 1024 * 1024, 4).await;
        {
            let mut m = srv.mock_cfg.lock().unwrap();
            m.decode_steps = 2;
        }

        let wav = tinymp4::encode_wav(tinymp4::AudioPcmF32 {
            sample_rate: 16_000,
            channels: 1,
            planar: &[0.25f32; 240],
        })
        .unwrap();

        // 1. Single-clip verbose_json transcription with prompt & language (no synthetic segments).
        let boundary = "----FlareTrTest";
        let mut body = Vec::new();
        body.extend_from_slice(
            format!("--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"clip.wav\"\r\nContent-Type: audio/wav\r\n\r\n")
                .as_bytes(),
        );
        body.extend_from_slice(&wav);
        body.extend_from_slice(
            format!(
                "\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"language\"\r\n\r\nen\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"prompt\"\r\n\r\nhello\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"response_format\"\r\n\r\nverbose_json\r\n--{boundary}--\r\n"
            )
            .as_bytes(),
        );
        let (st, _, resp_body) = http_call(
            srv.addr,
            "POST",
            "/v1/audio/transcriptions",
            &[("Content-Type", &format!("multipart/form-data; boundary={boundary}"))],
            &body,
        )
        .await;
        assert_eq!(st, 200, "body: {}", String::from_utf8_lossy(&resp_body));
        let parsed: serde_json::Value = serde_json::from_slice(&resp_body).unwrap();
        assert_eq!(parsed["task"], "transcribe");
        assert_eq!(parsed["language"], "en");
        let segs = parsed["segments"].as_array().expect("verbose_json segments array");
        assert_eq!(segs.len(), 1);
        assert_eq!(segs[0]["start"], 0.0);
        assert!((segs[0]["end"].as_f64().unwrap() - 0.015).abs() < 1e-6);

        // 1b. Multi-chunk WAV (`400` samples > `max_samples = 256`) stitches monotonic chunk
        // offsets (`[0.0, 0.016]` + `[0.016, 0.025]`), while exceeding the 128-chunk ceiling
        // (`33_000 > 128 * 256`) fails closed with HTTP 400.
        let multi_chunk_wav = tinymp4::encode_wav(tinymp4::AudioPcmF32 {
            sample_rate: 16_000,
            channels: 1,
            planar: &[0.25f32; 400],
        })
        .unwrap();
        let mut multi_body = Vec::new();
        multi_body.extend_from_slice(
            format!("--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"multi.wav\"\r\n\r\n")
                .as_bytes(),
        );
        multi_body.extend_from_slice(&multi_chunk_wav);
        multi_body.extend_from_slice(
            format!("\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"response_format\"\r\n\r\nverbose_json\r\n--{boundary}--\r\n")
                .as_bytes(),
        );
        let (st, _, resp_body) = http_call(
            srv.addr,
            "POST",
            "/v1/audio/transcriptions",
            &[("Content-Type", &format!("multipart/form-data; boundary={boundary}"))],
            &multi_body,
        )
        .await;
        assert_eq!(st, 200, "multi-chunk body: {}", String::from_utf8_lossy(&resp_body));
        let multi_parsed: serde_json::Value = serde_json::from_slice(&resp_body).unwrap();
        let multi_segs = multi_parsed["segments"].as_array().unwrap();
        assert_eq!(multi_segs.len(), 2);
        assert_eq!(multi_segs[0]["start"], 0.0);
        assert!((multi_segs[0]["end"].as_f64().unwrap() - 0.016).abs() < 1e-6);
        assert!((multi_segs[1]["start"].as_f64().unwrap() - 0.016).abs() < 1e-6);
        assert!((multi_segs[1]["end"].as_f64().unwrap() - 0.025).abs() < 1e-6);

        let too_long_wav = tinymp4::encode_wav(tinymp4::AudioPcmF32 {
            sample_rate: 16_000,
            channels: 1,
            planar: &[0.25f32; 33_000],
        })
        .unwrap();
        let mut long_body = Vec::new();
        long_body.extend_from_slice(
            format!("--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"long.wav\"\r\n\r\n")
                .as_bytes(),
        );
        long_body.extend_from_slice(&too_long_wav);
        long_body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
        let (st, _, resp_body) = http_call(
            srv.addr,
            "POST",
            "/v1/audio/transcriptions",
            &[("Content-Type", &format!("multipart/form-data; boundary={boundary}"))],
            &long_body,
        )
        .await;
        assert_eq!(st, 400, "oversized duration must return 400: {}", String::from_utf8_lossy(&resp_body));

        // 2. Streaming SSE transcription
        let mut sse_body = Vec::new();
        sse_body.extend_from_slice(
            format!("--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"clip.wav\"\r\n\r\n")
                .as_bytes(),
        );
        sse_body.extend_from_slice(&wav);
        sse_body.extend_from_slice(
            format!("\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"stream\"\r\n\r\ntrue\r\n--{boundary}--\r\n")
                .as_bytes(),
        );
        let (st, headers, resp_body) = http_call(
            srv.addr,
            "POST",
            "/v1/audio/transcriptions",
            &[("Content-Type", &format!("multipart/form-data; boundary={boundary}"))],
            &sse_body,
        )
        .await;
        assert_eq!(st, 200, "sse body: {}", String::from_utf8_lossy(&resp_body));
        assert!(headers
            .get("content-type")
            .is_some_and(|v| v.to_ascii_lowercase().contains("text/event-stream")));
        let sse_str = String::from_utf8_lossy(&resp_body);
        assert!(sse_str.contains("event: transcript.text.done"));

        // 3. Translation endpoint
        let mut tr_body = Vec::new();
        tr_body.extend_from_slice(
            format!("--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"clip.wav\"\r\n\r\n")
                .as_bytes(),
        );
        tr_body.extend_from_slice(&wav);
        tr_body.extend_from_slice(
            format!("\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"response_format\"\r\n\r\nverbose_json\r\n--{boundary}--\r\n")
                .as_bytes(),
        );
        let (st, _, resp_body) = http_call(
            srv.addr,
            "POST",
            "/v1/audio/translations",
            &[("Content-Type", &format!("multipart/form-data; boundary={boundary}"))],
            &tr_body,
        )
        .await;
        assert_eq!(st, 200, "translation body: {}", String::from_utf8_lossy(&resp_body));
        let parsed: serde_json::Value = serde_json::from_slice(&resp_body).unwrap();
        assert_eq!(parsed["task"], "translate");

        // 3b. Translation template does not consume `prompt`, so passing `prompt` returns 400.
        let mut tr_prompt_body = Vec::new();
        tr_prompt_body.extend_from_slice(
            format!("--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"clip.wav\"\r\n\r\n")
                .as_bytes(),
        );
        tr_prompt_body.extend_from_slice(&wav);
        tr_prompt_body.extend_from_slice(
            format!("\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"prompt\"\r\n\r\nhint\r\n--{boundary}--\r\n")
                .as_bytes(),
        );
        let (st, _, resp_body) = http_call(
            srv.addr,
            "POST",
            "/v1/audio/translations",
            &[("Content-Type", &format!("multipart/form-data; boundary={boundary}"))],
            &tr_prompt_body,
        )
        .await;
        assert_eq!(st, 400, "translation prompt rejection: {}", String::from_utf8_lossy(&resp_body));
        let parsed: serde_json::Value = serde_json::from_slice(&resp_body).unwrap();
        assert_eq!(parsed["error"]["code"], "unsupported_feature");

        // 4. Reject timestamp_granularities without verbose_json/diarized_json, unknown granularities,
        // and unsupported chunking_strategy (both "auto" and "server_vad").
        for (field, val, expected_code) in [
            ("timestamp_granularities[]", "word", "invalid_request"),
            ("timestamp_granularities[]", "phoneme", "invalid_request"),
            ("chunking_strategy", "auto", "unsupported_feature"),
            ("chunking_strategy", "server_vad", "unsupported_feature"),
        ] {
            let mut bad_body = Vec::new();
            bad_body.extend_from_slice(
                format!("--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"clip.wav\"\r\n\r\n")
                    .as_bytes(),
            );
            bad_body.extend_from_slice(&wav);
            bad_body.extend_from_slice(
                format!("\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"{field}\"\r\n\r\n{val}\r\n--{boundary}--\r\n")
                    .as_bytes(),
            );
            let (st, _, resp_body) = http_call(
                srv.addr,
                "POST",
                "/v1/audio/transcriptions",
                &[("Content-Type", &format!("multipart/form-data; boundary={boundary}"))],
                &bad_body,
            )
            .await;
            assert_eq!(st, 400, "{field}={val} must fail closed");
            let parsed: serde_json::Value = serde_json::from_slice(&resp_body).unwrap();
            assert_eq!(parsed["error"]["code"], expected_code);
        }

        // 5. Loopback EOS filtering and explicit temperature clamping.
        {
            let mut m = srv.mock_cfg.lock().unwrap();
            m.decode_steps = 2;
            m.terminal_eos_token = Some(0);
        }
        let mut temp_body = Vec::new();
        temp_body.extend_from_slice(
            format!("--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"clip.wav\"\r\n\r\n")
                .as_bytes(),
        );
        temp_body.extend_from_slice(&wav);
        temp_body.extend_from_slice(
            format!("\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"temperature\"\r\n\r\n0.0\r\n--{boundary}--\r\n")
                .as_bytes(),
        );
        let (st, _, resp_body) = http_call(
            srv.addr,
            "POST",
            "/v1/audio/transcriptions",
            &[("Content-Type", &format!("multipart/form-data; boundary={boundary}"))],
            &temp_body,
        )
        .await;
        assert_eq!(st, 200);
        let parsed: serde_json::Value = serde_json::from_slice(&resp_body).unwrap();
        assert!(
            !parsed["text"].as_str().unwrap_or("").contains("<eos>"),
            "EOS token leaked into buffered transcript: {parsed}"
        );
        // Verify temperature=0.0 clamped to sampling_ranges.temperature.min (0.1).
        {
            let subs = srv.recorded.lock().unwrap();
            let init = subs
                .iter()
                .rev()
                .find(|s| {
                    matches!(
                        s.kind,
                        crate::execution::GraphKind::Init | crate::execution::GraphKind::Restore
                    )
                })
                .expect("recorded clamped temperature Init/Restore submission");
            let temp = f32::from_le_bytes(init.uploads["admission_parameters"][0..4].try_into().unwrap());
            assert!((temp - 0.1).abs() < 1e-5, "expected temperature clamped to 0.1, got {temp}");
        }

        let (st, _, resp_body) = http_call(
            srv.addr,
            "POST",
            "/v1/audio/transcriptions",
            &[("Content-Type", &format!("multipart/form-data; boundary={boundary}"))],
            &sse_body,
        )
        .await;
        assert_eq!(st, 200);
        // Verify omitted temperature inherited sampling_defaults (0.6, top_k=20).
        {
            let subs = srv.recorded.lock().unwrap();
            let init = subs
                .iter()
                .rev()
                .find(|s| {
                    matches!(
                        s.kind,
                        crate::execution::GraphKind::Init | crate::execution::GraphKind::Restore
                    )
                })
                .expect("recorded default sampling Init/Restore submission");
            let temp = f32::from_le_bytes(init.uploads["admission_parameters"][0..4].try_into().unwrap());
            let top_k = i32::from_le_bytes(init.uploads["admission_top_k"][0..4].try_into().unwrap());
            assert!(
                (temp - 0.6).abs() < 1e-5 && top_k == 20,
                "expected inherited defaults (0.6, top_k=20), got ({temp}, {top_k})"
            );
        }
        let sse_text = String::from_utf8_lossy(&resp_body);
        assert!(sse_text.contains("transcript.text.done"));
        assert!(
            !sse_text.contains("<eos>"),
            "EOS token leaked into SSE transcript: {sse_text}"
        );

        srv.shutdown();
    }

    #[tokio::test]
    async fn dedicated_asr_core_rejects_text_routes_and_supports_translation_only_cores() {
        use crate::model::contract::TranscriptionFrontendContract;

        // Translation-only dedicated ASR core (empty prompt_template, empty assistant_marker).
        let (manifest, config) = asr_manifest_and_config(
            true,
            256,
            TranscriptionFrontendContract {
                prompt_template: String::new(),
                translation_prompt_template: "translate:{{ audio_samples }}".into(),
                languages: vec!["en".into()],
                default_language: "en".into(),
                default_max_tokens_per_second: 16,
                default_max_tokens_offset: 16,
            },
        );
        let srv = AudioTestServer::start_with_config(manifest, config, 16, 1024 * 1024, 4).await;
        assert!(srv.state.capabilities.is_dedicated_audio_transcription());
        assert!(!srv.state.capabilities.serves_audio_transcription());
        assert!(srv.state.capabilities.serves_audio_translation());

        // All text/chat/completions/responses/messages routes must fail closed with HTTP 400 unsupported_feature.
        let chat_payload = br#"{"model":"tts-alias","messages":[{"role":"user","content":"hi"}]}"#;
        let comp_payload = br#"{"model":"tts-alias","prompt":"hi"}"#;
        let resp_payload = br#"{"model":"tts-alias","input":"hi"}"#;
        let msg_payload = br#"{"model":"tts-alias","max_tokens":16,"messages":[{"role":"user","content":"hi"}]}"#;
        for (path, payload, extra_headers) in [
            ("/v1/completions", comp_payload.as_slice(), vec![]),
            ("/v1/chat/completions", chat_payload.as_slice(), vec![]),
            ("/v1/responses", resp_payload.as_slice(), vec![]),
            ("/v1/messages", msg_payload.as_slice(), vec![("anthropic-version", "2023-06-01")]),
        ] {
            let mut hdrs = vec![("Content-Type", "application/json")];
            hdrs.extend(extra_headers);
            let (st, _, resp_body) = http_call(srv.addr, "POST", path, &hdrs, payload).await;
            assert_eq!(st, 400, "dedicated ASR must reject {path}: {}", String::from_utf8_lossy(&resp_body));
        }

        // Native gRPC continuation RPCs must also fail closed on dedicated ASR cores.
        {
            use super::super::grpc::{
                ContinuationsGrpc,
                proto::{
                    CreateContinuationRequest, DeleteContinuationRequest, GetCapabilitiesRequest,
                    GetContinuationRequest, continuation_service_server::ContinuationService,
                },
            };
            let grpc = ContinuationsGrpc::new(srv.state.clone());
            assert_eq!(
                grpc.get_capabilities(tonic::Request::new(GetCapabilitiesRequest {}))
                    .await
                    .unwrap_err()
                    .code(),
                tonic::Code::FailedPrecondition
            );
            assert_eq!(
                grpc.create_continuation(tonic::Request::new(
                    CreateContinuationRequest::default()
                ))
                .await
                .unwrap_err()
                .code(),
                tonic::Code::FailedPrecondition
            );
            assert_eq!(
                grpc.get_continuation(tonic::Request::new(GetContinuationRequest {
                    continuation_id: "c1".into(),
                }))
                .await
                .unwrap_err()
                .code(),
                tonic::Code::FailedPrecondition
            );
            assert_eq!(
                grpc.delete_continuation(tonic::Request::new(DeleteContinuationRequest {
                    continuation_id: "c1".into(),
                    ..Default::default()
                }))
                .await
                .unwrap_err()
                .code(),
                tonic::Code::FailedPrecondition
            );
        }

        // Translation-only core rejects /v1/audio/transcriptions with 400 unsupported_feature and
        // serves /v1/audio/translations with 200.
        let wav = tinymp4::encode_wav(tinymp4::AudioPcmF32 {
            sample_rate: 16_000,
            channels: 1,
            planar: &[0.2f32; 64],
        })
        .unwrap();
        let boundary = "----FlareDedAsr";
        let mut body = Vec::new();
        body.extend_from_slice(
            format!("--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\n\r\n")
                .as_bytes(),
        );
        body.extend_from_slice(&wav);
        body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
        let (st, _, resp_body) = http_call(
            srv.addr,
            "POST",
            "/v1/audio/transcriptions",
            &[("Content-Type", &format!("multipart/form-data; boundary={boundary}"))],
            &body,
        )
        .await;
        assert_eq!(st, 400);
        let parsed: serde_json::Value = serde_json::from_slice(&resp_body).unwrap();
        assert_eq!(parsed["error"]["code"], "unsupported_feature");

        let (st, _, resp_body) = http_call(
            srv.addr,
            "POST",
            "/v1/audio/translations",
            &[("Content-Type", &format!("multipart/form-data; boundary={boundary}"))],
            &body,
        )
        .await;
        assert_eq!(st, 200, "translation-only core must serve translations: {}", String::from_utf8_lossy(&resp_body));

        srv.shutdown();
    }

    #[test]
    fn transcription_prepare_audio_rejects_oversized_wav_before_resampling() {
        let audio_input = AudioInputCapabilities {
            feature_slots: 2,
            sample_rate: 16_000,
            channels: 1,
            max_samples: 1_600, // 0.1 s max
            supports_ref_text: false,
        };
        // Low-sample-rate 1 kHz WAV with 200 samples (0.2 s): tiny input payload, but would
        // expand to 3,200 samples (> 1,600 max_samples) if resampled unconditionally.
        let low_sr_pcm = vec![0.1f32; 200];
        let low_sr_wav = tinymp4::encode_wav(tinymp4::AudioPcmF32 {
            sample_rate: 1_000,
            channels: 1,
            planar: &low_sr_pcm,
        })
        .unwrap();
        let err =
            prepare_transcription_audio(&audio_input, axum::body::Bytes::from(low_sr_wav)).unwrap_err();
        assert!(
            err.to_string().contains("exceeds maximum supported duration"),
            "expected pre-resample duration rejection, got: {err}"
        );

        // Matching sample rate too short (<16) and too long (>max_samples) also rejected.
        let short_wav = tinymp4::encode_wav(tinymp4::AudioPcmF32 {
            sample_rate: 16_000,
            channels: 1,
            planar: &[0.1f32; 8],
        })
        .unwrap();
        let err_short =
            prepare_transcription_audio(&audio_input, axum::body::Bytes::from(short_wav)).unwrap_err();
        assert!(err_short.to_string().contains("too short"), "{err_short}");

        let long_wav = tinymp4::encode_wav(tinymp4::AudioPcmF32 {
            sample_rate: 16_000,
            channels: 1,
            planar: &[0.1f32; 1_601],
        })
        .unwrap();
        let err_long =
            prepare_transcription_audio(&audio_input, axum::body::Bytes::from(long_wav)).unwrap_err();
        assert!(err_long.to_string().contains("exceeds maximum supported duration"), "{err_long}");
    }

    #[test]
    fn transcription_prompt_passes_admission_for_3d_positions_vision_and_core_params() {
        use crate::model::contract::{
            CoreParameter, ImageTokenLayout, TranscriptionFrontendContract,
        };

        let (_, mut config) = asr_manifest_and_config(
            false,
            1_600,
            TranscriptionFrontendContract {
                prompt_template: "audio:{{ audio_samples }}".into(),
                translation_prompt_template: String::new(),
                languages: vec!["en".into()],
                default_language: String::new(),
                default_max_tokens_per_second: 8,
                default_max_tokens_offset: 16,
            },
        );
        config.contract.frontend.position_dimensions = 3;
        config.contract.frontend.image_tokens = Some(ImageTokenLayout {
            feature_token: 99,
            span: None,
            video_feature_token: None,
        });
        config.contract.frontend.rejected_tokens = vec![98];
        config.contract.core_parameters = vec![CoreParameter {
            name: "steering_scale".into(),
            default_value: 0.25,
            range: None,
        }];

        let frontend = test_audio_frontend()
            .with_transcription_templates(Some("audio:{{ audio_samples }}"), None)
            .unwrap();
        let chunk = PreparedAudioInput {
            sample_rate: 16_000,
            channels: 1,
            samples_per_channel: 320,
            planar: vec![0.0f32; 320],
        };
        let prompt = build_transcription_prompt_for_config(
            &frontend,
            &config,
            chunk.clone(),
            TranscriptionTask::Transcribe,
            Some("en"),
            Some(0),
            None,
            config.sampling_defaults.clone(),
            crate::cache::PrefixCacheWritePolicy::Default,
        )
        .unwrap();
        // Prompt reaching or exceeding max_sequence_tokens returns AdmissionError::Context.
        let mut tight_cfg = config.clone();
        tight_cfg.limits.max_sequence_tokens = prompt.tokens.len();
        let Err(ctx_err) = build_transcription_prompt_for_config(
            &frontend,
            &tight_cfg,
            chunk.clone(),
            TranscriptionTask::Transcribe,
            Some("en"),
            Some(0),
            None,
            tight_cfg.sampling_defaults.clone(),
            crate::cache::PrefixCacheWritePolicy::Default,
        ) else {
            panic!("expected AdmissionError::Context when prompt reaches max_sequence_tokens");
        };
        assert!(
            matches!(ctx_err, crate::Error::Admission(AdmissionError::Context(_))),
            "expected AdmissionError::Context, got {ctx_err:?}"
        );

        assert_eq!(prompt.data.positions.len(), prompt.tokens.len());
        assert_eq!(prompt.data.vision_token_indices, vec![-1; prompt.tokens.len()]);
        assert_eq!(prompt.core_parameters.get("steering_scale"), Some(&0.25));
        crate::model::admission::validate_prompt(&config, &prompt).unwrap();

        // Rejected token inside rendered prompt must be refused before admission.
        let mut rejected_cfg = config.clone();
        rejected_cfg.contract.frontend.rejected_tokens = vec![prompt.tokens[0]];
        assert!(build_transcription_prompt_for_config(
            &frontend,
            &rejected_cfg,
            chunk.clone(),
            TranscriptionTask::Transcribe,
            Some("en"),
            Some(0),
            None,
            config.sampling_defaults.clone(),
            crate::cache::PrefixCacheWritePolicy::Default,
        )
        .is_err());

        // Image feature token inside rendered prompt without vision inputs must be refused.
        let mut feat_cfg = config.clone();
        feat_cfg.contract.frontend.image_tokens = Some(ImageTokenLayout {
            feature_token: prompt.tokens[0],
            span: None,
            video_feature_token: None,
        });
        assert!(build_transcription_prompt_for_config(
            &frontend,
            &feat_cfg,
            chunk.clone(),
            TranscriptionTask::Transcribe,
            Some("en"),
            Some(0),
            None,
            config.sampling_defaults.clone(),
            crate::cache::PrefixCacheWritePolicy::Default,
        )
        .is_err());

        // Video feature token inside rendered prompt without vision inputs must also be refused.
        let mut video_feat_cfg = config.clone();
        video_feat_cfg.contract.frontend.image_tokens = Some(ImageTokenLayout {
            feature_token: 99,
            span: None,
            video_feature_token: Some(prompt.tokens[0]),
        });
        assert!(build_transcription_prompt_for_config(
            &frontend,
            &video_feat_cfg,
            chunk.clone(),
            TranscriptionTask::Transcribe,
            Some("en"),
            Some(0),
            None,
            config.sampling_defaults.clone(),
            crate::cache::PrefixCacheWritePolicy::Default,
        )
        .is_err());

        // Scoped image span token inside rendered prompt without image inputs must be refused.
        let mut span_cfg = config.clone();
        span_cfg.contract.frontend.image_tokens = Some(ImageTokenLayout {
            feature_token: 99,
            span: Some(crate::model::contract::ImageSpan {
                start_token: prompt.tokens[0],
                end_token: 97,
                max_tokens: 16,
                interior_tokens: vec![],
                unscoped_tokens: vec![],
            }),
            video_feature_token: None,
        });
        assert!(build_transcription_prompt_for_config(
            &frontend,
            &span_cfg,
            chunk.clone(),
            TranscriptionTask::Transcribe,
            Some("en"),
            Some(0),
            None,
            config.sampling_defaults.clone(),
            crate::cache::PrefixCacheWritePolicy::Default,
        )
        .is_err());

        // Untrusted caller `language` (when `tf.languages` is empty) must not synthesize special
        // control tokens in `<|{{ language }}|>` templates, while allowlisted or core-default
        // languages keep control-token rendering intact.
        let tok_json = serde_json::json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [
                { "id": 7, "content": "<|en|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true },
                { "id": 8, "content": "<|special|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true },
                { "id": 9, "content": "<|zh|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": false }
            ],
            "normalizer": null,
            "pre_tokenizer": { "type": "WhitespaceSplit" },
            "post_processor": null,
            "decoder": null,
            "model": {
                "type": "WordLevel",
                "vocab": {
                    "<unk>": 0,
                    "a": 1,
                    "b": 2,
                    "en": 3,
                    "special": 4,
                    "sys:": 5,
                    "zh": 6
                },
                "unk_token": "<unk>"
            }
        });
        let tok_dir = std::env::temp_dir().join(format!(
            "flare-asr-lang-ctrl-test-{}-{}",
            std::process::id(),
            super::super::images::os_random_seed()
        ));
        fs::create_dir_all(&tok_dir).unwrap();
        let tok_path = tok_dir.join("tokenizer.json");
        let tok_bytes = serde_json::to_vec(&tok_json).unwrap();
        fs::write(&tok_path, &tok_bytes).unwrap();
        use sha2::{Digest, Sha256};
        let tok_sha = format!("{:x}", Sha256::digest(&tok_bytes));
        let lang_fe = crate::frontend::Frontend::load_with_settings_unmarked(
            crate::frontend::FrontendAssets {
                tokenizer: crate::frontend::Asset {
                    path: tok_path,
                    sha256: tok_sha,
                    range: None,
                },
                tokens: crate::frontend::TokenizerSettings::default(),
                chat_template: None,
            },
            serde_json::Map::new(),
            &crate::frontend::FrontendSettings {
                prompt_encoder: crate::frontend::PromptEncoder::RawText,
                image_placeholder_token_id: None,
                tokenizer: crate::frontend::TokenizerSettings::default(),
                eos_token_ids: vec![0],
                template_encoding: crate::frontend::TemplateEncoding::Text,
                image: None,
                video: None,
            },
        )
        .unwrap()
        .with_transcription_templates(Some("sys: <|{{ language }}|> {{ prompt or '' }}"), None)
        .unwrap();
        let _ = fs::remove_dir_all(&tok_dir);

        // 1. Allowlisted language (`tf.languages` non-empty) preserves `<|en|>` control token.
        let mut allowlisted_cfg = config.clone();
        allowlisted_cfg.contract.frontend.transcription = Some(TranscriptionFrontendContract {
            prompt_template: "sys: <|{{ language }}|> {{ prompt or '' }}".into(),
            translation_prompt_template: String::new(),
            languages: vec!["en".into()],
            default_language: String::new(),
            default_max_tokens_per_second: 8,
            default_max_tokens_offset: 16,
        });
        let allowlisted_prompt = build_transcription_prompt_for_config(
            &lang_fe,
            &allowlisted_cfg,
            chunk.clone(),
            TranscriptionTask::Transcribe,
            Some("en"),
            Some(0),
            None,
            config.sampling_defaults.clone(),
            crate::cache::PrefixCacheWritePolicy::Default,
        )
        .unwrap();
        assert!(
            allowlisted_prompt.tokens.contains(&7),
            "allowlisted language must emit <|en|> control token (id 7): {:?}",
            allowlisted_prompt.tokens
        );

        // 2. Core default language (even with empty `tf.languages`) preserves `<|en|>` control token.
        let mut default_lang_cfg = config.clone();
        default_lang_cfg.contract.frontend.transcription = Some(TranscriptionFrontendContract {
            prompt_template: "sys: <|{{ language }}|> {{ prompt or '' }}".into(),
            translation_prompt_template: String::new(),
            languages: Vec::new(),
            default_language: "en".into(),
            default_max_tokens_per_second: 8,
            default_max_tokens_offset: 16,
        });
        let default_lang_prompt = build_transcription_prompt_for_config(
            &lang_fe,
            &default_lang_cfg,
            chunk.clone(),
            TranscriptionTask::Transcribe,
            Some("en"),
            None,
            None,
            config.sampling_defaults.clone(),
            crate::cache::PrefixCacheWritePolicy::Default,
        )
        .unwrap();
        assert!(
            default_lang_prompt.tokens.contains(&7),
            "core default language must emit <|en|> control token (id 7): {:?}",
            default_lang_prompt.tokens
        );

        // 3. Open language (`tf.languages` empty) with caller-supplied `"special"` or `"<|special|>"`
        // must NOT synthesize `<|special|>` (id 8).
        for untrusted in ["special", "<|special|>"] {
            let blocked_prompt = build_transcription_prompt_for_config(
                &lang_fe,
                &default_lang_cfg,
                chunk.clone(),
                TranscriptionTask::Transcribe,
                Some(untrusted),
                None,
                None,
                config.sampling_defaults.clone(),
                crate::cache::PrefixCacheWritePolicy::Default,
            )
            .unwrap();
            assert!(
                !blocked_prompt.tokens.contains(&8),
                "unallowlisted language {untrusted:?} must not synthesize <|special|> (id 8): {:?}",
                blocked_prompt.tokens
            );
        }

        // 4. Dynamically composed non-special (`special: false`) added token `<|zh|>` (id 9):
        // allowlisted `language = "zh"` emits id 9 exactly once even when `prompt = "<|zh|>"`,
        // while unallowlisted `language = "zh"` (with empty `tf.languages`) cannot synthesize id 9.
        let mut nonspecial_allowlisted_cfg = config.clone();
        nonspecial_allowlisted_cfg.contract.frontend.transcription =
            Some(TranscriptionFrontendContract {
                prompt_template: "sys: <|{{ language }}|> {{ prompt or '' }}".into(),
                translation_prompt_template: String::new(),
                languages: vec!["en".into(), "zh".into()],
                default_language: String::new(),
                default_max_tokens_per_second: 8,
                default_max_tokens_offset: 16,
            });
        let nonspecial_allowlisted = build_transcription_prompt_for_config(
            &lang_fe,
            &nonspecial_allowlisted_cfg,
            chunk.clone(),
            TranscriptionTask::Transcribe,
            Some("zh"),
            Some(1),
            Some("<|zh|>"),
            config.sampling_defaults.clone(),
            crate::cache::PrefixCacheWritePolicy::Default,
        )
        .unwrap();
        assert_eq!(
            nonspecial_allowlisted
                .tokens
                .iter()
                .filter(|&&id| id == 9)
                .count(),
            1,
            "allowlisted <|zh|> must emit id 9 once while caller prompt <|zh|> is isolated: {:?}",
            nonspecial_allowlisted.tokens
        );

        let nonspecial_blocked = build_transcription_prompt_for_config(
            &lang_fe,
            &default_lang_cfg,
            chunk.clone(),
            TranscriptionTask::Transcribe,
            Some("zh"),
            None,
            Some("<|zh|>"),
            config.sampling_defaults.clone(),
            crate::cache::PrefixCacheWritePolicy::Default,
        )
        .unwrap();
        assert!(
            !nonspecial_blocked.tokens.contains(&9),
            "unallowlisted language/prompt must not synthesize non-special added token <|zh|> (id 9): {:?}",
            nonspecial_blocked.tokens
        );
    }

    #[tokio::test]
    async fn audio_transcriptions_returns_413_on_oversized_body_and_errors_on_midstream_abort() {
        use crate::model::contract::TranscriptionFrontendContract;

        let (manifest, config) = asr_manifest_and_config(
            false,
            160,
            TranscriptionFrontendContract {
                prompt_template: "audio:{{ audio_samples }}".into(),
                translation_prompt_template: String::new(),
                languages: vec!["en".into()],
                default_language: String::new(),
                default_max_tokens_per_second: 8,
                default_max_tokens_offset: 16,
            },
        );
        // Tiny max_body_bytes (1 KiB) to verify HTTP 413 Payload Too Large.
        let srv = AudioTestServer::start_with_config(manifest.clone(), config.clone(), 16, 1024, 2).await;
        let big_wav = tinymp4::encode_wav(tinymp4::AudioPcmF32 {
            sample_rate: 16_000,
            channels: 1,
            planar: &vec![0.1f32; 1_000], // ~2 KiB WAV > 1 KiB cap
        })
        .unwrap();
        let boundary = "----FlareTr413";
        let mut body = Vec::new();
        body.extend_from_slice(
            format!("--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"big.wav\"\r\n\r\n")
                .as_bytes(),
        );
        body.extend_from_slice(&big_wav);
        body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
        let (st, _, resp_body) = http_call(
            srv.addr,
            "POST",
            "/v1/audio/transcriptions",
            &[("Content-Type", &format!("multipart/form-data; boundary={boundary}"))],
            &body,
        )
        .await;
        assert_eq!(st, 413, "oversized upload must return 413: {}", String::from_utf8_lossy(&resp_body));

        // Mid-stream device error: buffered returns 5xx error (not 200).
        {
            let mut m = srv.mock_cfg.lock().unwrap();
            m.decode_steps = 3;
            m.fail_on_decode_step = Some(1);
        }
        let small_wav = tinymp4::encode_wav(tinymp4::AudioPcmF32 {
            sample_rate: 16_000,
            channels: 1,
            planar: &[0.1f32; 64],
        })
        .unwrap();
        let mut small_body = Vec::new();
        small_body.extend_from_slice(
            format!("--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"s.wav\"\r\n\r\n")
                .as_bytes(),
        );
        small_body.extend_from_slice(&small_wav);
        small_body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
        let (st, _, _) = http_call(
            srv.addr,
            "POST",
            "/v1/audio/transcriptions",
            &[("Content-Type", &format!("multipart/form-data; boundary={boundary}"))],
            &small_body,
        )
        .await;
        assert!(st >= 500, "mid-stream abort must fail buffered request, got HTTP {st}");
        srv.shutdown();

        // Fresh server for SSE mid-stream device error: must emit `event: error` without
        // `transcript.text.done`.
        let srv_sse = AudioTestServer::start_with_config(manifest, config, 16, 1024 * 1024, 2).await;
        {
            let mut m = srv_sse.mock_cfg.lock().unwrap();
            m.decode_steps = 3;
            m.fail_on_decode_step = Some(1);
        }
        let mut small_sse = Vec::new();
        small_sse.extend_from_slice(
            format!("--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"s.wav\"\r\n\r\n")
                .as_bytes(),
        );
        small_sse.extend_from_slice(&small_wav);
        small_sse.extend_from_slice(
            format!("\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"stream\"\r\n\r\ntrue\r\n--{boundary}--\r\n")
                .as_bytes(),
        );
        let (st, _, resp_body) = http_call(
            srv_sse.addr,
            "POST",
            "/v1/audio/transcriptions",
            &[("Content-Type", &format!("multipart/form-data; boundary={boundary}"))],
            &small_sse,
        )
        .await;
        assert_eq!(st, 200);
        let sse_text = String::from_utf8_lossy(&resp_body);
        assert!(sse_text.contains("event: error"), "SSE abort must emit event: error: {sse_text}");
        assert!(
            !sse_text.contains("transcript.text.done"),
            "SSE abort must not emit transcript.text.done: {sse_text}"
        );

        srv_sse.shutdown();
    }

    #[tokio::test]
    async fn audio_speech_idle_sleep_and_wake_on_request() {
        use crate::execution::{SleepController, SleepLevel, SleepOutcome, SleepStatus, WakeOutcome};
        use std::sync::atomic::AtomicUsize;

        struct AudioMockSleep {
            sleep_calls: AtomicUsize,
            wake_calls: AtomicUsize,
            state: Mutex<SleepStatus>,
        }
        impl SleepController for AudioMockSleep {
            fn validate(&self, _level: SleepLevel) -> Result<()> {
                Ok(())
            }
            fn status(&self) -> SleepStatus {
                *self.state.lock().unwrap()
            }
            fn sleep(&self, level: SleepLevel) -> Result<SleepOutcome> {
                self.sleep_calls.fetch_add(1, Ordering::AcqRel);
                let mut s = self.state.lock().unwrap();
                s.is_sleeping = true;
                s.level = Some(level.as_u8());
                s.reclaimed_bytes = 8u64 << 30;
                Ok(SleepOutcome {
                    level: level.as_u8(),
                    reclaimed_bytes: 8u64 << 30,
                    kept_mapped_bytes: 0,
                    host_backup_bytes: 8u64 << 30,
                })
            }
            fn wake(&self) -> Result<WakeOutcome> {
                self.wake_calls.fetch_add(1, Ordering::AcqRel);
                let mut s = self.state.lock().unwrap();
                *s = SleepStatus::default();
                Ok(WakeOutcome {
                    restored_bytes: 8u64 << 30,
                })
            }
        }

        let (manifest, config) = audio_speech_manifest_and_config(true, vec!["en"], false, false);
        let capabilities = Arc::new(
            crate::model::CoreCapabilities::from_contract(&config.contract, &manifest).unwrap(),
        );
        let frontend = Arc::new(test_audio_frontend());
        let recorded = Arc::new(Mutex::new(Vec::new()));
        let mock_cfg = Arc::new(Mutex::new(MockAudioConfig::default()));
        let runtime = Arc::new(
            ModelRuntime::start_with_executor(
                manifest,
                config,
                8,
                64,
                frontend.clone(),
                crate::scheduler::PolicyConfig::default(),
                crate::scheduler::DiffusionPolicyConfig::default(),
                move |m| Ok(MockAudioExecutor::new(m, recorded, mock_cfg, 64)),
            )
            .unwrap(),
        );
        let mock_sleep = Arc::new(AudioMockSleep {
            sleep_calls: AtomicUsize::new(0),
            wake_calls: AtomicUsize::new(0),
            state: Mutex::new(SleepStatus::default()),
        });
        runtime.attach_sleep_controller(mock_sleep.clone());

        let dir = std::env::temp_dir().join(format!(
            "flare-audio-wake-voices-{}-{}",
            std::process::id(),
            super::super::images::os_random_seed()
        ));
        let store = Arc::new(VoiceStore::new(dir.clone()).unwrap());
        let served_names = vec!["tts-alias".to_owned()];
        let response_model =
            super::super::models::response_name(runtime.config(), &served_names).to_owned();
        let (shutdown_tx, _) = tokio::sync::watch::channel(false);
        let state = Arc::new(HttpState {
            first_response: Arc::new(super::super::latency::FirstResponseSamples::default()),
            log_to_stderr: false,
            runtime: ServingRuntime::Text {
                model: runtime.clone(),
                grammar: None,
            },
            capabilities,
            frontend,
            images: None,
            frontend_slots: Arc::new(tokio::sync::Semaphore::new(2)),
            ingress_slots: Arc::new(tokio::sync::Semaphore::new(4)),
            max_body_bytes: 256 * 1024,
            frontend_capacity: 2,
            ingress_capacity: 4,
            run: super::super::run_id(),
            ids: AtomicU64::new(1),
            api_key: None,
            allowed_origins: Vec::new(),
            videos: None,
            voice_store: Some(store),
            responses: Arc::new(crate::server::responses::ResponseStore::default()),
            continuations: Arc::new(crate::server::continuations::ContinuationStore::default()),
            websockets: Arc::default(),
            served_names: served_names.clone(),
            thinking_token_budget: None,
            context_hint: String::new(),
            capacity_hint: String::new(),
            response_model,
            started: std::time::Instant::now(),
            generated: Mutex::new(std::collections::VecDeque::new()),
            accepting: Mutex::new(true),
            sleep_paused_admission: std::sync::atomic::AtomicBool::new(false),
            sleep_on_idle: Some(std::time::Duration::from_millis(80)),
            sleep_on_idle_level: crate::execution::IdleSleepLevel::Auto,
            wake_on_request: true,
            last_activity_ms: AtomicU64::new(0),
            shutdown_tx: shutdown_tx.clone(),
            admin_lock: Arc::new(tokio::sync::Mutex::new(())),
            in_flight_wake: Mutex::new(None),
            chat_prefixes: Mutex::new(crate::server::http::ChatPrefixCache::default()),
            prefill_pool: std::sync::OnceLock::new(),
        });
        let idle_state = state.clone();
        let idle_task = tokio::spawn(async move {
            super::super::idle_sleep_loop(idle_state, std::time::Duration::from_millis(80)).await;
        });
        let app = super::super::router(state.clone(), &served_names, 256 * 1024);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let serving = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
        while !runtime.sleep_status().is_sleeping && std::time::Instant::now() < deadline {
            tokio::time::sleep(std::time::Duration::from_millis(15)).await;
        }
        assert!(runtime.sleep_status().is_sleeping);
        assert_eq!(mock_sleep.sleep_calls.load(Ordering::Acquire), 1);

        let wav = make_wav(24_000, 1, 64, 0.25);
        let wav_b64 = base64::engine::general_purpose::STANDARD.encode(&wav);
        let body = serde_json::to_vec(&json!({
            "model": "tts-alias",
            "input": "hello",
            "ref_audio": wav_b64,
            "language": "en",
            "response_format": "wav"
        }))
        .unwrap();
        let (st, _, bytes) = http_call(
            addr,
            "POST",
            "/v1/audio/speech",
            &[("Content-Type", "application/json")],
            &body,
        )
        .await;
        assert_eq!(st, 200, "body={}", String::from_utf8_lossy(&bytes));
        assert!(!runtime.sleep_status().is_sleeping);
        assert_eq!(mock_sleep.wake_calls.load(Ordering::Acquire), 1);

        let _ = shutdown_tx.send(true);
        let _ = idle_task.await;
        serving.abort();
        let shutdown = runtime.close();
        assert!(shutdown.drained);
        let _ = fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn stalled_speech_and_voice_bodies_return_request_timeout() {
        use axum::body::Body;
        use futures_util::stream;

        let server = AudioTestServer::start(true, vec!["english"], false, false, 16, 4096, 4).await;
        let catalog = Arc::new(super::super::models::ModelCatalog::new(
            server.runtime.config(),
            &server.state.capabilities,
            &["tts-alias".to_owned()],
            None,
        ));
        let permit = server
            .state
            .ingress_slots
            .clone()
            .acquire_owned()
            .await
            .unwrap();
        let stalled_speech = Request::builder()
            .method("POST")
            .uri("/v1/audio/speech")
            .header("content-type", "application/json")
            .body(Body::from_stream(stream::pending::<
                std::result::Result<axum::body::Bytes, std::io::Error>,
            >()))
            .unwrap();
        let response = create_speech_with_timeout(
            server.state.clone(),
            catalog,
            Arc::new(permit),
            stalled_speech,
            std::time::Duration::from_millis(40),
        )
        .await;
        assert_eq!(response.status(), StatusCode::REQUEST_TIMEOUT);

        let stalled_voice = Request::builder()
            .method("POST")
            .uri("/v1/audio/voices")
            .header("content-type", "multipart/form-data; boundary=BOUNDARY")
            .body(Body::from_stream(stream::pending::<
                std::result::Result<axum::body::Bytes, std::io::Error>,
            >()))
            .unwrap();
        let multipart = <Multipart as axum::extract::FromRequest<Arc<HttpState>>>::from_request(
            stalled_voice,
            &server.state,
        )
        .await
        .unwrap();
        let response = create_voice_with_timeout(
            server.state.clone(),
            multipart,
            std::time::Duration::from_millis(40),
        )
        .await;
        assert_eq!(response.status(), StatusCode::REQUEST_TIMEOUT);
        server.shutdown();
    }

    #[tokio::test]
    async fn stalled_transcription_body_returns_request_timeout() {
        use axum::body::Body;
        use crate::model::contract::TranscriptionFrontendContract;
        use futures_util::stream;

        let (manifest, config) = asr_manifest_and_config(
            true,
            160,
            TranscriptionFrontendContract {
                prompt_template: "audio:{{ audio_samples }}".into(),
                translation_prompt_template: String::new(),
                languages: vec!["en".into()],
                default_language: "en".into(),
                default_max_tokens_per_second: 8,
                default_max_tokens_offset: 16,
            },
        );
        let server = AudioTestServer::start_with_config(manifest, config, 16, 4096, 2).await;
        let catalog = Arc::new(super::super::models::ModelCatalog::new(
            server.runtime.config(),
            &server.state.capabilities,
            &["asr-alias".to_owned()],
            None,
        ));
        let permit = server
            .state
            .ingress_slots
            .clone()
            .acquire_owned()
            .await
            .unwrap();
        let stalled = Request::builder()
            .method("POST")
            .uri("/v1/audio/transcriptions")
            .header("content-type", "multipart/form-data; boundary=BOUNDARY")
            .body(Body::from_stream(stream::pending::<
                std::result::Result<axum::body::Bytes, std::io::Error>,
            >()))
            .unwrap();
        let response = handle_audio_text_with_timeout(
            server.state.clone(),
            &catalog,
            Arc::new(permit),
            stalled,
            TranscriptionTask::Transcribe,
            std::time::Duration::from_millis(40),
        )
        .await
        .unwrap();
        assert_eq!(response.status(), StatusCode::REQUEST_TIMEOUT);
        server.shutdown();
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn diffusion_audio_speech_http_discovery_formats_streaming_rejections_and_cancel() {
        use crate::model::contract::{CoreParameter, CoreParameterRange};
        use std::sync::atomic::AtomicBool;
        use std::time::Duration;
        use tokio::io::AsyncWriteExt;

        let (manifest, mut config) = super::super::diffusion_runtime::tests::test_standalone_diffusion_audio_manifest_and_config(
            vec![CoreParameter {
                name: "speed".into(),
                default_value: 1.0,
                range: Some(CoreParameterRange { min: 0.5, max: 2.0 }),
            }],
        );
        // Restrict input_vocabulary (`~` == 126 is OOV) and add rejected token (`!` == 33),
        // and declare speech metadata to verify `/v1/audio/voices` gates AR-only flags off.
        config.contract.input_vocabulary = 123;
        config.contract.frontend.rejected_tokens.push(b'!' as u32);
        config.contract.frontend.speech = Some(crate::model::contract::SpeechFrontendContract {
            languages: vec!["english".into()],
            default_language: "english".into(),
            supports_instructions: true,
            default_max_tokens_per_input_token: 0,
            default_max_tokens_offset: 0,
        });
        let recorded = Arc::new(Mutex::new(Vec::new()));
        let recorded_exec = recorded.clone();
        let denoise_gate = Arc::new(AtomicBool::new(true));
        let gate_exec = denoise_gate.clone();
        let exec_manifest = manifest.clone();
        let runtime = Arc::new(
            super::super::diffusion_runtime::DiffusionRuntime::start_with_executor(
                &manifest,
                config,
                8,
                64,
                crate::scheduler::DiffusionPolicyConfig::default(),
                move || {
                    let mut exec =
                        super::super::diffusion_runtime::tests::MockDiffusionExecutor::new(
                            exec_manifest,
                            Arc::new(|_, _, _| Vec::new()),
                        );
                    exec.recorded = recorded_exec;
                    exec.hold_gates
                        .insert(crate::execution::GraphKind::DiffusionDenoise, gate_exec);
                    Ok(exec)
                },
            )
            .unwrap(),
        );
        let capabilities = Arc::new(runtime.capabilities().clone());
        let frontend = Arc::new(test_audio_frontend());
        let served_names = vec!["diff-audio".to_owned()];
        let response_model =
            super::super::models::response_name(runtime.config(), &served_names).to_owned();
        let ingress_slots = Arc::new(tokio::sync::Semaphore::new(2));
        let max_body_bytes = 4 * 1024 * 1024;
        let state = Arc::new(HttpState {
            first_response: Arc::new(super::super::latency::FirstResponseSamples::default()),
            log_to_stderr: false,
            runtime: ServingRuntime::Diffusion(runtime.clone()),
            capabilities,
            frontend,
            images: None,
            frontend_slots: Arc::new(tokio::sync::Semaphore::new(2)),
            ingress_slots: ingress_slots.clone(),
            websockets: Arc::default(),
            max_body_bytes,
            frontend_capacity: 2,
            ingress_capacity: 2,
            run: super::super::run_id(),
            ids: AtomicU64::new(1),
            api_key: None,
            allowed_origins: Vec::new(),
            videos: None,
            voice_store: None,
            responses: Arc::new(crate::server::responses::ResponseStore::default()),
            continuations: Arc::new(crate::server::continuations::ContinuationStore::default()),
            served_names: served_names.clone(),
            thinking_token_budget: None,
            context_hint: String::new(),
            capacity_hint: String::new(),
            response_model,
            started: std::time::Instant::now(),
            generated: Mutex::new(std::collections::VecDeque::new()),
            accepting: Mutex::new(true),
            sleep_paused_admission: AtomicBool::new(false),
            sleep_on_idle: None,
            sleep_on_idle_level: crate::execution::IdleSleepLevel::Auto,
            wake_on_request: false,
            last_activity_ms: AtomicU64::new(0),
            shutdown_tx: tokio::sync::watch::channel(false).0,
            admin_lock: Arc::new(tokio::sync::Mutex::new(())),
            in_flight_wake: Mutex::new(None),
            chat_prefixes: Mutex::new(crate::server::http::ChatPrefixCache::default()),
            prefill_pool: std::sync::OnceLock::new(),
        });
        let app = super::super::router(state.clone(), &served_names, max_body_bytes);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let serving = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        // 1. Discovery endpoints advertise audio_speech mode, endpoints, and capabilities.
        let (st, _, info_body) = http_call(addr, "GET", "/v1/model/info", &[], &[]).await;
        assert_eq!(st, 200);
        let info: serde_json::Value = serde_json::from_slice(&info_body).unwrap();
        assert_eq!(info["data"][0]["model_info"]["mode"], "audio_speech");
        let endpoints = info["data"][0]["model_info"]["supported_endpoints"]
            .as_array()
            .unwrap();
        assert!(endpoints.iter().any(|v| v == "/v1/audio/speech"));
        assert!(endpoints.iter().any(|v| v == "/v1/audio/voices"));

        let (st, _, show_body) = http_call(
            addr,
            "POST",
            "/api/show",
            &[("Content-Type", "application/json")],
            br#"{"model":"diff-audio"}"#,
        )
        .await;
        assert_eq!(st, 200);
        let show: serde_json::Value = serde_json::from_slice(&show_body).unwrap();
        assert!(
            show["capabilities"]
                .as_array()
                .unwrap()
                .iter()
                .any(|v| v == "audio_speech")
        );

        // GET /v1/audio/voices gates AR-only metadata off on standalone diffusion audio cores; POST rejects cloning with 400.
        let (st, _, voices_body) = http_call(addr, "GET", "/v1/audio/voices", &[], &[]).await;
        assert_eq!(st, 200);
        let voices_json: serde_json::Value = serde_json::from_slice(&voices_body).unwrap();
        assert_eq!(voices_json["voice_cloning"], false);
        assert_eq!(voices_json["supports_instructions"], false);
        assert_eq!(voices_json["supports_ref_text"], false);
        assert_eq!(voices_json["languages"], json!([]));
        assert_eq!(voices_json["default_language"], json!(""));
        assert_eq!(voices_json["voices"], json!([]));

        let boundary = "----flare-diff-audio-boundary";
        let wav_ref = make_wav(24_000, 1, 32, 0.25);
        let mp = build_multipart(
            boundary,
            &[("name", None, b"alice"), ("audio", Some("a.wav"), &wav_ref)],
        );
        let ct = format!("multipart/form-data; boundary={boundary}");
        let (st, _, _) = http_call(addr, "POST", "/v1/audio/voices", &[("Content-Type", &ct)], &mp).await;
        assert_eq!(st, 400);

        // 2. Buffered WAV, PCM, and FLAC synthesis with verified speed & seed GPU upload bytes.
        recorded.lock().unwrap().clear();
        let wav_req = json!({
            "model": "diff-audio",
            "input": "hello world",
            "response_format": "wav",
            "speed": 1.25,
            "seed": 42
        })
        .to_string();
        let (st, hdrs, wav_bytes) = http_call(
            addr,
            "POST",
            "/v1/audio/speech",
            &[("Content-Type", "application/json")],
            wav_req.as_bytes(),
        )
        .await;
        assert_eq!(st, 200);
        assert_eq!(hdrs.get("x-audio-sample-rate").map(String::as_str), Some("24000"));
        assert_eq!(hdrs.get("x-audio-channels").map(String::as_str), Some("2"));
        assert_eq!(hdrs.get("content-type").map(String::as_str), Some("audio/wav"));
        assert!(wav_bytes.starts_with(b"RIFF"));
        assert_eq!(&wav_bytes[8..12], b"WAVE");
        assert_eq!(wav_bytes.len(), 44 + 2 * 64 * 2);
        {
            let steps = recorded.lock().unwrap();
            let denoise = steps
                .iter()
                .find(|s| s.kind == crate::execution::GraphKind::DiffusionDenoise)
                .expect("expected DiffusionDenoise step");
            let uploaded_speed =
                f32::from_le_bytes(denoise.uploads["speed"][0..4].try_into().unwrap());
            let uploaded_seed =
                i64::from_le_bytes(denoise.uploads["sampling_seed"][0..8].try_into().unwrap());
            assert!((uploaded_speed - 1.25).abs() < 1e-6, "speed={uploaded_speed}");
            assert_eq!(uploaded_seed, 42);
        }

        let pcm_req = json!({
            "model": "diff-audio",
            "input": "hello world",
            "response_format": "pcm"
        })
        .to_string();
        let (st, hdrs, pcm_bytes) = http_call(
            addr,
            "POST",
            "/v1/audio/speech",
            &[("Content-Type", "application/json")],
            pcm_req.as_bytes(),
        )
        .await;
        assert_eq!(st, 200);
        assert_eq!(hdrs.get("content-type").map(String::as_str), Some("audio/pcm"));
        assert_eq!(pcm_bytes.len(), 2 * 64 * 2);

        let flac_req = json!({
            "model": "diff-audio",
            "input": "hello world",
            "response_format": "flac"
        })
        .to_string();
        let (st, hdrs, flac_bytes) = http_call(
            addr,
            "POST",
            "/v1/audio/speech",
            &[("Content-Type", "application/json")],
            flac_req.as_bytes(),
        )
        .await;
        assert_eq!(st, 200);
        assert_eq!(hdrs.get("content-type").map(String::as_str), Some("audio/flac"));
        assert!(flac_bytes.starts_with(b"fLaC"));

        // 3. Streamed raw audio and SSE (speech.audio.delta + speech.audio.done).
        let stream_req = json!({
            "model": "diff-audio",
            "input": "hello world",
            "response_format": "pcm",
            "stream": true,
            "stream_format": "audio"
        })
        .to_string();
        let (st, hdrs, raw_stream) = http_call(
            addr,
            "POST",
            "/v1/audio/speech",
            &[("Content-Type", "application/json")],
            stream_req.as_bytes(),
        )
        .await;
        assert_eq!(st, 200);
        let streamed_pcm = if hdrs
            .get("transfer-encoding")
            .is_some_and(|v| v.contains("chunked"))
        {
            decode_chunked_body(&raw_stream).unwrap()
        } else {
            raw_stream
        };
        assert_eq!(streamed_pcm, pcm_bytes);
        assert_eq!(ingress_slots.available_permits(), 2);

        let sse_req = json!({
            "model": "diff-audio",
            "input": "hello world",
            "response_format": "pcm",
            "stream": true,
            "stream_format": "sse"
        })
        .to_string();
        let (st, hdrs, raw_sse) = http_call(
            addr,
            "POST",
            "/v1/audio/speech",
            &[("Content-Type", "application/json")],
            sse_req.as_bytes(),
        )
        .await;
        assert_eq!(st, 200);
        assert_eq!(hdrs.get("content-type").map(String::as_str), Some("text/event-stream"));
        let sse_bytes = if hdrs
            .get("transfer-encoding")
            .is_some_and(|v| v.contains("chunked"))
        {
            decode_chunked_body(&raw_sse).unwrap()
        } else {
            raw_sse
        };
        let sse_text = String::from_utf8(sse_bytes).unwrap();
        assert!(sse_text.contains("event: speech.audio.delta"));
        assert!(sse_text.contains("event: speech.audio.done"));
        let expected_b64 = base64::engine::general_purpose::STANDARD.encode(&pcm_bytes);
        assert!(sse_text.contains(&expected_b64));
        assert_eq!(ingress_slots.available_permits(), 2);

        // 4. Rejections: empty input, over-capacity prompt, OOV/rejected tokens, unknown/conflicting core_parameters, AR params, voice/ref_audio/ref_text, instructions, language, mp3, unknown model.
        for bad in [
            json!({"input": "   "}),
            json!({"input": "hello world", "model": "wrong-model"}),
            json!({"input": "hello world", "response_format": "mp3"}),
            json!({"input": "hello world", "temperature": 0.7}),
            json!({"input": "hello world", "max_tokens": 16}),
            json!({"input": "hello world", "language": "english"}),
            json!({"input": "hello world", "voice": "alice"}),
            json!({"input": "hello world", "ref_audio": "AAAA"}),
            json!({"input": "hello world", "ref_text": "transcript"}),
            json!({"input": "hello world", "instructions": "speak fast"}),
            json!({"input": "hello world", "core_parameters": {"unknown_param": 1.0}}),
            json!({"input": "hello world", "speed": 1.25, "core_parameters": {"speed": 0.75}}),
            json!({"input": "hello!"}),
            json!({"input": "hello~"}),
            json!({"input": "hello world ".repeat(40)}),
        ] {
            let body = bad.to_string();
            let (st, _, _) = http_call(
                addr,
                "POST",
                "/v1/audio/speech",
                &[("Content-Type", "application/json")],
                body.as_bytes(),
            )
            .await;
            assert_eq!(st, 400, "expected 400 for payload {bad}");
        }
        assert!(matches!(
            resolve_speech_core_parameters(
                &runtime.config().contract,
                None,
                Some([("speed".to_owned(), f32::NAN)].into_iter().collect()),
            ),
            Err(Error::Admission(AdmissionError::Invalid(_)))
        ));

        // 5. Client disconnect while DiffusionDenoise is held cancels generation and releases ingress permit.
        denoise_gate.store(false, Ordering::Release);
        {
            let mut stream = tokio::net::TcpStream::connect(addr).await.unwrap();
            let req = format!(
                "POST /v1/audio/speech HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                stream_req.len(),
                stream_req
            );
            stream.write_all(req.as_bytes()).await.unwrap();
            let deadline = std::time::Instant::now() + Duration::from_secs(2);
            while ingress_slots.available_permits() == 2 && std::time::Instant::now() < deadline {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
            assert_eq!(ingress_slots.available_permits(), 1);
            drop(stream);
        }
        denoise_gate.store(true, Ordering::Release);
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        while ingress_slots.available_permits() < 2 && std::time::Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert_eq!(ingress_slots.available_permits(), 2);

        let (st, _, _) = http_call(
            addr,
            "POST",
            "/v1/audio/speech",
            &[("Content-Type", "application/json")],
            pcm_req.as_bytes(),
        )
        .await;
        assert_eq!(st, 200);
        assert_eq!(ingress_slots.available_permits(), 2);

        serving.abort();
        let shutdown = runtime.close();
        assert!(shutdown.drained);
        assert!(shutdown.error.is_none());
    }

    fn build_special_audio_frontend(
        chat_tpl: Option<&str>,
        asr_tpl: Option<&str>,
        tl_tpl: Option<&str>,
        extra_special_tokens: &[&str],
    ) -> crate::frontend::Frontend {
        use sha2::{Digest, Sha256};

        let dir = std::env::temp_dir().join(format!(
            "flare-audio-special-tok-{}-{}",
            std::process::id(),
            super::super::images::os_random_seed()
        ));
        fs::create_dir_all(&dir).unwrap();
        let tok_path = dir.join("tokenizer.json");
        let vocab: tokenizers::models::bpe::Vocab = (0u32..128)
            .map(|id| ((id as u8 as char).to_string(), id))
            .collect();
        let bpe = tokenizers::models::bpe::BPE::builder()
            .vocab_and_merges(vocab, Vec::new())
            .build()
            .unwrap();
        let mut tok = tokenizers::Tokenizer::new(bpe);
        tok.with_decoder(Some(tokenizers::decoders::fuse::Fuse::default()));
        if !extra_special_tokens.is_empty() {
            let added: Vec<tokenizers::AddedToken> = extra_special_tokens
                .iter()
                .map(|&s| tokenizers::AddedToken::from(s, true))
                .collect();
            tok.add_special_tokens(added).unwrap();
        }
        let raw = tok.to_string(false).unwrap().into_bytes();
        let digest = format!("{:x}", Sha256::digest(&raw));
        fs::write(&tok_path, &raw).unwrap();

        let chat_asset = chat_tpl.map(|tpl| {
            let p = dir.join("chat_template.jinja");
            let bytes = tpl.as_bytes();
            let d = format!("{:x}", Sha256::digest(bytes));
            fs::write(&p, bytes).unwrap();
            crate::frontend::Asset {
                path: p,
                sha256: d,
                range: None,
            }
        });
        let encoder = if chat_asset.is_some() {
            crate::frontend::PromptEncoder::Jinja
        } else {
            crate::frontend::PromptEncoder::RawText
        };
        let settings = crate::frontend::FrontendSettings {
            prompt_encoder: encoder,
            image_placeholder_token_id: None,
            tokenizer: crate::frontend::TokenizerSettings::default(),
            eos_token_ids: Vec::new(),
            template_encoding: crate::frontend::TemplateEncoding::default(),
            image: None,
            video: None,
        };
        let frontend = crate::frontend::Frontend::load_with_settings(
            crate::frontend::FrontendAssets {
                tokenizer: crate::frontend::Asset {
                    path: tok_path,
                    sha256: digest,
                    range: None,
                },
                tokens: crate::frontend::TokenizerSettings::default(),
                chat_template: chat_asset,
            },
            serde_json::Map::new(),
            &settings,
        )
        .unwrap()
        .with_transcription_templates(asr_tpl, tl_tpl)
        .unwrap();
        let _ = fs::remove_dir_all(&dir);
        frontend
    }

    #[test]
    fn structured_audio_tags_timestamps_words_srt_vtt_diarized_and_non_spoofing() {
        let specials = [
            "<|startoftranscript|>",
            "<|transcribe|>",
            "<|0.00|>",
            "<|1.20|>",
            "<|2.00|>",
            "<|4.50|>",
            "<|30.00|>",
            "<|lang:ja|>",
            "<|zh|>",
            "<|speaker:SPEAKER_01|>",
            "<|spk:2|>",
            "<|event:67:/m/028ght:Applause:0.887:1.20:2.00|>",
            "<|audio_event:Laughter:0.614|>",
            "<|emotion:happy:0.81|>",
            "<|vad:0.72:0.76:0.68|>",
            "<|prosody:loudness_dbfs_mean=-18.4,pitch_hz_median=184.5|>",
        ];
        let fe = build_special_audio_frontend(None, Some("audio:{{ audio_samples }}"), None, &specials);
        let id_of = |s: &str| -> u32 {
            let ids = fe.encode(s, false).unwrap();
            assert_eq!(ids.len(), 1, "expected single special token for {s}");
            ids[0]
        };

        // 1. Multi-chunk (`0..30s` + `30..45s`) timed segments + metadata tags + non-spoofing of
        // spoken literal `"<|0.00|>"` encoded via `encode_ordinary`.
        let mut chunk0 = vec![
            id_of("<|startoftranscript|>"),
            id_of("<|lang:ja|>"),
            id_of("<|transcribe|>"),
            id_of("<|prosody:loudness_dbfs_mean=-18.4,pitch_hz_median=184.5|>"),
            id_of("<|event:67:/m/028ght:Applause:0.887:1.20:2.00|>"),
            id_of("<|0.00|>"),
            id_of("<|speaker:SPEAKER_01|>"),
            id_of("<|emotion:happy:0.81|>"),
            id_of("<|vad:0.72:0.76:0.68|>"),
        ];
        chunk0.extend(fe.encode_ordinary(" Hello <|0.00|> <|lang:fr|> world!").unwrap());
        chunk0.push(id_of("<|2.00|>"));

        let mut chunk1 = vec![
            id_of("<|1.20|>"),
            id_of("<|spk:2|>"),
            id_of("<|audio_event:Laughter:0.614|>"),
        ];
        chunk1.extend(fe.encode_ordinary(" Second chunk turn.").unwrap());
        chunk1.push(id_of("<|4.50|>"));

        let allowed_langs = vec!["en".to_owned(), "ja".to_owned(), "zh".to_owned()];
        let parsed = parse_transcription_chunks(
            &fe,
            &allowed_langs,
            45.0,
            &[(0.0, 30.0, chunk0), (30.0, 15.0, chunk1)],
        )
        .unwrap();

        assert_eq!(parsed.detected_language.as_deref(), Some("ja"));
        assert_eq!(
            parsed.text,
            "Hello <|0.00|> <|lang:fr|> world! Second chunk turn."
        );
        assert_eq!(parsed.segments.len(), 2);
        assert_eq!(parsed.segments[0].start, 0.0);
        assert_eq!(parsed.segments[0].end, 2.0);
        assert_eq!(parsed.segments[0].speaker.as_deref(), Some("SPEAKER_01"));
        assert_eq!(
            parsed.segments[0].text,
            " Hello <|0.00|> <|lang:fr|> world!"
        );
        // Chunk 1 timestamps (`1.20`..`4.50`) accumulate the 30.0s chunk offset monotonically (`31.2`..`34.5`).
        assert_eq!(parsed.segments[1].start, 31.2);
        assert_eq!(parsed.segments[1].end, 34.5);
        assert_eq!(parsed.segments[1].speaker.as_deref(), Some("SPEAKER_02"));

        // SRT and VTT formatting.
        let srt = format_segments_srt(&parsed.segments);
        assert_eq!(
            srt,
            "1\n00:00:00,000 --> 00:00:02,000\nHello <|0.00|> <|lang:fr|> world!\n\n\
             2\n00:00:31,200 --> 00:00:34,500\nSecond chunk turn.\n\n"
        );
        let vtt = format_segments_vtt(&parsed.segments);
        assert_eq!(
            vtt,
            "WEBVTT\n\n\
             00:00:00.000 --> 00:00:02.000\nHello <|0.00|> <|lang:fr|> world!\n\n\
             00:00:31.200 --> 00:00:34.500\nSecond chunk turn.\n"
        );

        // `verbose_json` with `"word"` granularity, `audio_events`, and `paralinguistics`.
        let mut gran = TimestampGranularities::default();
        gran.push_raw("[\"segment\", \"word\"]").unwrap();
        let verbose = build_structured_transcription_json(
            TranscriptionTask::Transcribe,
            "ja",
            45.0,
            &parsed,
            gran,
            false,
        );
        assert_eq!(verbose["language"], "ja");
        assert_eq!(verbose["duration"], 45.0);
        let words = verbose["words"].as_array().unwrap();
        assert_eq!(words.len(), 7);
        assert_eq!(words[0]["word"], "Hello");
        assert_eq!(words[0]["start"], 0.0);
        assert_eq!(words[3]["end"], 2.0);
        assert_eq!(words[4]["word"], "Second");
        assert_eq!(words[4]["start"], 31.2);
        assert_eq!(words[6]["end"], 34.5);
        for pair in words.windows(2) {
            assert!(pair[0]["end"].as_f64().unwrap() <= pair[1]["start"].as_f64().unwrap());
        }
        let events = verbose["audio_events"].as_array().unwrap();
        assert_eq!(events.len(), 2);
        assert_eq!(events[0]["index"], 67);
        assert_eq!(events[0]["mid"], "/m/028ght");
        assert_eq!(events[0]["label"], "Applause");
        assert_eq!(events[0]["start"], 1.2);
        assert_eq!(events[0]["end"], 2.0);
        assert_eq!(events[1]["label"], "Laughter");
        assert_eq!(events[1]["start"], 31.2);
        assert_eq!(events[1]["end"], 34.5);
        assert_eq!(verbose["paralinguistics"]["loudness_dbfs_mean"], -18.4);
        assert_eq!(verbose["paralinguistics"]["pitch_hz_median"], 184.5);
        assert_eq!(verbose["paralinguistics"]["emotion"]["dominant"], "happy");
        assert_eq!(verbose["paralinguistics"]["emotion"]["valence"], 0.76);
        assert_eq!(verbose["paralinguistics"]["emotion"]["arousal"], 0.72);
        assert_eq!(verbose["paralinguistics"]["emotion"]["dominance"], 0.68);

        // `diarized_json` defaults `speaker` to `"SPEAKER_00"` when no speaker tag was emitted.
        let plain_tokens = fe.encode_ordinary("Untagged utterance").unwrap();
        let plain_parsed =
            parse_transcription_chunks(&fe, &allowed_langs, 2.5, &[(0.0, 2.5, plain_tokens)])
                .unwrap();
        let diarized = build_structured_transcription_json(
            TranscriptionTask::Transcribe,
            "en",
            2.5,
            &plain_parsed,
            TimestampGranularities::default(),
            true,
        );
        assert_eq!(diarized["segments"][0]["speaker"], "SPEAKER_00");
        assert_eq!(diarized["segments"][0]["start"], 0.0);
        assert_eq!(diarized["segments"][0]["end"], 2.5);

        // 2. Stereo 2-channel multi-chunk splitting, `< 16`-sample trailing tail zero-padding,
        // and pre-resample decompression-bomb rejection.
        let stereo_cap = AudioInputCapabilities {
            feature_slots: 2,
            sample_rate: 16_000,
            channels: 2,
            max_samples: 100,
            supports_ref_text: false,
        };
        // 105 samples/ch -> chunk 0 has 100 samples, chunk 1 has 5 raw samples zero-padded to 16!
        let mut stereo_planar = Vec::with_capacity(210);
        stereo_planar.extend((0..105).map(|i| (i as f32) / 200.0));
        stereo_planar.extend((0..105).map(|i| -((i as f32) / 200.0)));
        let stereo_wav = tinymp4::encode_wav(tinymp4::AudioPcmF32 {
            sample_rate: 16_000,
            channels: 2,
            planar: &stereo_planar,
        })
        .unwrap();
        let (dur, chunks) = prepare_transcription_audio_chunks(&stereo_cap, &stereo_wav).unwrap();
        assert!((dur - (105.0 / 16_000.0)).abs() < 1e-9);
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0].audio.samples_per_channel, 100);
        assert_eq!(chunks[0].audio.planar.len(), 200);
        assert_eq!(chunks[1].audio.samples_per_channel, 16);
        assert_eq!(chunks[1].audio.planar.len(), 32);
        assert!((chunks[1].duration_s - (5.0 / 16_000.0)).abs() < 1e-9);
        // Channel 1's first sample in chunk 1 is at index 16 (`-100.0 / 200.0 = -0.5`), followed by 11 padded zeros.
        assert!((chunks[1].audio.planar[16] - (-100.0 / 200.0)).abs() < 1e-4);
        assert!(chunks[1].audio.planar[21..32].iter().all(|&x| x == 0.0));

        // 1 Hz WAV with 2,000 samples would expand to 32,000,000 samples (> 128 * 100 = 12,800) if resampled.
        let bomb_wav = tinymp4::encode_wav(tinymp4::AudioPcmF32 {
            sample_rate: 1,
            channels: 2,
            planar: &vec![0.1f32; 4_000],
        })
        .unwrap();
        let bomb_err = prepare_transcription_audio_chunks(&stereo_cap, &bomb_wav).unwrap_err();
        assert!(bomb_err.to_string().contains("exceeds maximum supported duration"));
    }

    #[tokio::test]
    async fn audio_transcriptions_live_http_srt_vtt_diarized_words_and_metadata() {
        use crate::model::contract::TranscriptionFrontendContract;

        let specials = [
            "<|0.00|>",
            "<|0.01|>",
            "<|0.02|>",
            "<|lang:zh|>",
            "<|speaker:SPEAKER_01|>",
            "<|event:Applause:0.91|>",
            "<|emotion:happy:0.85|>",
        ];
        let tpl = "task={{ task }}|ts={{ timestamps }}|n={{ audio_samples }}";
        let fe = build_special_audio_frontend(None, Some(tpl), Some(tpl), &specials);
        let id_of = |s: &str| -> i64 { i64::from(fe.encode(s, false).unwrap()[0]) };
        let mut scripted_seq = vec![
            id_of("<|lang:zh|>"),
            id_of("<|0.00|>"),
            id_of("<|speaker:SPEAKER_01|>"),
            id_of("<|event:Applause:0.91|>"),
            id_of("<|emotion:happy:0.85|>"),
        ];
        scripted_seq.extend(
            fe.encode_ordinary("Hi there")
                .unwrap()
                .into_iter()
                .map(i64::from),
        );
        scripted_seq.push(id_of("<|0.01|>"));

        let (mut manifest, mut config) = asr_manifest_and_config_with_vocab(
            false,
            256,
            256,
            TranscriptionFrontendContract {
                prompt_template: tpl.into(),
                translation_prompt_template: tpl.into(),
                languages: vec!["en".into(), "zh".into()],
                default_language: String::new(),
                default_max_tokens_per_second: 32,
                default_max_tokens_offset: 32,
            },
        );
        config.contract.frontend.rejected_tokens.clear();
        for g in &mut config.contract.graphs {
            g.inputs
                .retain(|b| b.source != crate::model::contract::ValueSource::LanguageIndex);
        }
        for g in &mut manifest.graphs {
            g.input_bindings
                .retain(|b| b.buffer_name != "language_indices");
        }

        let srv = AudioTestServer::start_with_config_and_frontend(
            manifest,
            config,
            fe,
            None,
            64,
            1024 * 1024,
            4,
        )
        .await;
        let wav = make_wav(16_000, 1, 160, 0.25); // 0.010 s
        let boundary = "----FlareLiveRichAsr";
        let ct = format!("multipart/form-data; boundary={boundary}");

        let unchunk = |hdrs: &std::collections::HashMap<String, String>, raw: Vec<u8>| -> Vec<u8> {
            if hdrs
                .get("transfer-encoding")
                .is_some_and(|v| v.to_ascii_lowercase().contains("chunked"))
            {
                decode_chunked_body(&raw).unwrap()
            } else {
                raw
            }
        };

        // 1. `json`, `text`, and `stream=true` SSE strip all timestamp/metadata special tokens.
        for fmt in ["json", "text"] {
            srv.mock_cfg
                .lock()
                .unwrap()
                .scripted_sequences
                .push_back(scripted_seq.clone());
            let mp = build_multipart(
                boundary,
                &[
                    ("file", Some("a.wav"), &wav),
                    ("response_format", None, fmt.as_bytes()),
                ],
            );
            let (st, hdrs, raw_body) =
                http_call(srv.addr, "POST", "/v1/audio/transcriptions", &[("Content-Type", &ct)], &mp).await;
            let body = unchunk(&hdrs, raw_body);
            assert_eq!(st, 200, "body={}", String::from_utf8_lossy(&body));
            if fmt == "json" {
                let v: Value = serde_json::from_slice(&body).unwrap();
                assert_eq!(v["text"], "Hi there");
            } else {
                assert_eq!(String::from_utf8(body).unwrap(), "Hi there");
            }
        }

        srv.mock_cfg
            .lock()
            .unwrap()
            .scripted_sequences
            .push_back(scripted_seq.clone());
        let sse_mp = build_multipart(
            boundary,
            &[
                ("file", Some("a.wav"), &wav),
                ("stream", None, b"true"),
            ],
        );
        let (st, hdrs, raw_sse_body) = http_call(
            srv.addr,
            "POST",
            "/v1/audio/transcriptions",
            &[("Content-Type", &ct)],
            &sse_mp,
        )
        .await;
        let sse_body = unchunk(&hdrs, raw_sse_body);
        assert_eq!(st, 200);
        let sse_str = String::from_utf8_lossy(&sse_body);
        assert!(sse_str.contains("\"text\":\"Hi there\""), "sse={sse_str}");
        assert!(!sse_str.contains("<|"), "special tokens leaked into SSE: {sse_str}");

        // 2. `srt` and `vtt`.
        srv.mock_cfg
            .lock()
            .unwrap()
            .scripted_sequences
            .push_back(scripted_seq.clone());
        let srt_mp = build_multipart(
            boundary,
            &[
                ("file", Some("a.wav"), &wav),
                ("response_format", None, b"srt"),
            ],
        );
        let (st, hdrs, raw_srt_body) = http_call(
            srv.addr,
            "POST",
            "/v1/audio/transcriptions",
            &[("Content-Type", &ct)],
            &srt_mp,
        )
        .await;
        let srt_body = unchunk(&hdrs, raw_srt_body);
        assert_eq!(st, 200);
        assert_eq!(
            String::from_utf8(srt_body).unwrap(),
            "1\n00:00:00,000 --> 00:00:00,010\nHi there\n\n"
        );

        srv.mock_cfg
            .lock()
            .unwrap()
            .scripted_sequences
            .push_back(scripted_seq.clone());
        let vtt_mp = build_multipart(
            boundary,
            &[
                ("file", Some("a.wav"), &wav),
                ("response_format", None, b"vtt"),
            ],
        );
        let (st, hdrs, raw_vtt_body) = http_call(
            srv.addr,
            "POST",
            "/v1/audio/transcriptions",
            &[("Content-Type", &ct)],
            &vtt_mp,
        )
        .await;
        let vtt_body = unchunk(&hdrs, raw_vtt_body);
        assert_eq!(st, 200);
        assert!(hdrs.get("content-type").is_some_and(|v| v.contains("text/vtt")));
        assert_eq!(
            String::from_utf8(vtt_body).unwrap(),
            "WEBVTT\n\n00:00:00.000 --> 00:00:00.010\nHi there\n"
        );

        // 3. `verbose_json` with repeated `timestamp_granularities[]` (`segment` + `word`) and auto-detected language.
        srv.mock_cfg
            .lock()
            .unwrap()
            .scripted_sequences
            .push_back(scripted_seq.clone());
        let verbose_mp = build_multipart(
            boundary,
            &[
                ("file", Some("a.wav"), &wav),
                ("response_format", None, b"verbose_json"),
                ("timestamp_granularities[]", None, b"segment"),
                ("timestamp_granularities[]", None, b"word"),
            ],
        );
        let (st, hdrs, raw_verbose_body) = http_call(
            srv.addr,
            "POST",
            "/v1/audio/transcriptions",
            &[("Content-Type", &ct)],
            &verbose_mp,
        )
        .await;
        let verbose_body = unchunk(&hdrs, raw_verbose_body);
        assert_eq!(st, 200, "verbose: {}", String::from_utf8_lossy(&verbose_body));
        let vj: Value = serde_json::from_slice(&verbose_body).unwrap();
        assert_eq!(vj["language"], "zh");
        assert_eq!(vj["text"], "Hi there");
        assert_eq!(vj["segments"][0]["speaker"], "SPEAKER_01");
        assert_eq!(vj["words"].as_array().unwrap().len(), 2);
        assert_eq!(vj["audio_events"][0]["label"], "Applause");
        assert_eq!(vj["paralinguistics"]["emotion"]["dominant"], "happy");

        // 4. `diarized_json` on `/v1/audio/translations` (both with explicit speaker tag and default `SPEAKER_00`).
        srv.mock_cfg
            .lock()
            .unwrap()
            .scripted_sequences
            .push_back(scripted_seq);
        let diar_mp = build_multipart(
            boundary,
            &[
                ("file", Some("a.wav"), &wav),
                ("response_format", None, b"diarized_json"),
            ],
        );
        let (st, hdrs, raw_diar_body) = http_call(
            srv.addr,
            "POST",
            "/v1/audio/translations",
            &[("Content-Type", &ct)],
            &diar_mp,
        )
        .await;
        let diar_body = unchunk(&hdrs, raw_diar_body);
        assert_eq!(st, 200);
        let dj: Value = serde_json::from_slice(&diar_body).unwrap();
        assert_eq!(dj["task"], "translate");
        assert_eq!(dj["segments"][0]["speaker"], "SPEAKER_01");

        srv.shutdown();
    }

    #[tokio::test]
    async fn omni_chat_audio_live_responses_previous_response_id_ws_messages_and_grpc() {
        use crate::execution::GraphKind;
        use crate::model::contract::TranscriptionFrontendContract;
        use futures_util::{SinkExt, StreamExt};
        use tokio_tungstenite::{connect_async, tungstenite::Message as WsMessage};

        let chat_tpl = concat!(
            "{%- for m in messages -%}",
            "<|im_start|>{{ m.role + '\\n' }}",
            "{%- if m.content is string -%}{{ m.content }}",
            "{%- else -%}{%- for p in m.content -%}",
            "{%- if p.type == 'audio' -%}<audio>./</audio>{%- else -%}{{ p.text }}{%- endif -%}",
            "{%- endfor -%}{%- endif -%}",
            "<|im_end|>{{ '\\n' }}{%- mark -%}",
            "{%- endfor -%}",
            "{%- if add_generation_prompt -%}<|im_start|>assistant{{ '\\n' }}{%- endif -%}"
        );
        let asr_tpl = "<|im_start|>user\n<|audio_start|>{{ '<|audio_pad|>' * (audio_samples // 16) }}<|audio_end|><|im_end|>\n";
        let specials = [
            "<|im_start|>",
            "<|im_end|>",
            "<|audio_start|>",
            "<|audio_pad|>",
            "<|audio_end|>",
        ];
        let fe = build_special_audio_frontend(Some(chat_tpl), Some(asr_tpl), None, &specials);
        let im_end_id = fe.encode("<|im_end|>", false).unwrap()[0];

        let (manifest, mut config) = asr_manifest_and_config_with_vocab(
            false,
            256,
            320,
            TranscriptionFrontendContract {
                prompt_template: asr_tpl.into(),
                translation_prompt_template: String::new(),
                languages: vec!["en".into()],
                default_language: String::new(),
                default_max_tokens_per_second: 16,
                default_max_tokens_offset: 16,
            },
        );
        config.contract.audio_input.feature_slots = 1;
        config.contract.frontend.assistant_marker = "<|im_start|>assistant\n".into();
        config.contract.frontend.rejected_tokens.clear();
        config.eos_token_ids = vec![im_end_id];

        let grammar = Arc::new(
            crate::grammar::GrammarCompiler::new(
                &crate::grammar::tests::byte_tokenizer(),
                320,
                &[256, 257],
                &[],
            )
            .unwrap(),
        );
        let srv = AudioTestServer::start_with_config_and_frontend(
            manifest,
            config,
            fe,
            Some(grammar),
            64,
            1024 * 1024,
            4,
        )
        .await;

        let wav_bytes = make_wav(16_000, 1, 160, 0.3); // 10 `<|audio_pad|>` soft tokens
        let wav_b64 = base64::engine::general_purpose::STANDARD.encode(&wav_bytes);
        let count_audio_encodes = || {
            srv.recorded
                .lock()
                .unwrap()
                .iter()
                .filter(|s| s.kind == GraphKind::AudioEncode)
                .count()
        };

        let parse_http_json = |hdrs: &std::collections::HashMap<String, String>, raw: Vec<u8>| -> Value {
            let bytes = if hdrs
                .get("transfer-encoding")
                .is_some_and(|v| v.to_ascii_lowercase().contains("chunked"))
            {
                decode_chunked_body(&raw).unwrap()
            } else {
                raw
            };
            serde_json::from_slice(&bytes).unwrap()
        };

        // 1. HTTP `POST /v1/responses` Turn 1 (`store: true`, flat `input_audio`) runs `AudioEncode` once.
        srv.recorded.lock().unwrap().clear();
        let turn1_req = json!({
            "model": "tts-alias",
            "store": true,
            "max_output_tokens": 4,
            "input": [{
                "type": "message",
                "role": "user",
                "content": [
                    {"type": "input_audio", "data": wav_b64, "format": "wav"},
                    {"type": "input_text", "text": "Identify this clip."}
                ]
            }]
        })
        .to_string();
        let (st, t1_hdrs, t1_body) = http_call(
            srv.addr,
            "POST",
            "/v1/responses",
            &[("Content-Type", "application/json")],
            turn1_req.as_bytes(),
        )
        .await;
        assert_eq!(st, 200, "t1: {}", String::from_utf8_lossy(&t1_body));
        let t1_json = parse_http_json(&t1_hdrs, t1_body);
        let resp1_id = t1_json["id"].as_str().unwrap().to_owned();
        assert_eq!(count_audio_encodes(), 1);

        // 2. HTTP `POST /v1/responses` Turn 2 (`previous_response_id`, text-only follow-up):
        // Prefix-cache HIT reuses Turn 1's speech-salted KV pages and launches ZERO new `AudioEncode` steps!
        srv.recorded.lock().unwrap().clear();
        let turn2_req = json!({
            "model": "tts-alias",
            "store": true,
            "previous_response_id": resp1_id,
            "max_output_tokens": 4,
            "input": "Follow-up question on the audio."
        })
        .to_string();
        let (st, t2_hdrs, t2_body) = http_call(
            srv.addr,
            "POST",
            "/v1/responses",
            &[("Content-Type", "application/json")],
            turn2_req.as_bytes(),
        )
        .await;
        assert_eq!(st, 200, "t2: {}", String::from_utf8_lossy(&t2_body));
        let t2_json = parse_http_json(&t2_hdrs, t2_body);
        assert!(
            t2_json["usage"]["input_tokens_details"]["cached_tokens"]
                .as_u64()
                .unwrap_or(0)
                > 0,
            "expected GPU KV prefix-cache hit on Turn 2, got usage={}",
            t2_json["usage"]
        );
        assert_eq!(
            count_audio_encodes(),
            0,
            "prefix-cache hit on text follow-up turn must skip AudioEncode"
        );

        // 3. Evict all GPU KV prefix pages via `POST /v1/cache/reset`, then chain Turn 2b from `resp1_id`:
        // Prefix-cache MISS must re-run `AudioEncode` with Turn 1's retained audio reference!
        let (rst_st, _, _) = http_call(srv.addr, "POST", "/v1/cache/reset", &[], &[]).await;
        assert_eq!(rst_st, 200);
        srv.recorded.lock().unwrap().clear();
        let (st, _, t2_miss_body) = http_call(
            srv.addr,
            "POST",
            "/v1/responses",
            &[("Content-Type", "application/json")],
            turn2_req.as_bytes(),
        )
        .await;
        assert_eq!(st, 200, "t2 miss: {}", String::from_utf8_lossy(&t2_miss_body));
        assert_eq!(
            count_audio_encodes(),
            1,
            "prefix-cache miss on text follow-up turn must re-encode retained Turn 1 audio"
        );

        // 4. WebSocket `GET /v1/responses` (`store: false` connection-local `previous_response_id` chaining).
        let (mut ws, _) = connect_async(format!("ws://{}/v1/responses", srv.addr))
            .await
            .unwrap();
        srv.recorded.lock().unwrap().clear();
        ws.send(WsMessage::Text(
            json!({
                "type": "response.create",
                "model": "tts-alias",
                "max_output_tokens": 3,
                "input": [{
                    "type": "message",
                    "role": "user",
                    "content": [
                        {"type": "input_audio", "data": wav_b64, "format": "wav"},
                        {"type": "input_text", "text": "WS turn 1"}
                    ]
                }]
            })
            .to_string()
            .into(),
        ))
        .await
        .unwrap();
        let mut ws_resp1_id = None;
        while let Some(Ok(frame)) = ws.next().await {
            if let WsMessage::Text(txt) = frame {
                let ev: Value = serde_json::from_str(&txt).unwrap();
                if matches!(
                    ev["type"].as_str(),
                    Some("response.completed" | "response.incomplete")
                ) {
                    ws_resp1_id = Some(ev["response"]["id"].as_str().unwrap().to_owned());
                    break;
                }
            }
        }
        let ws_resp1_id = ws_resp1_id.expect("WS turn 1 terminal event");
        assert_eq!(count_audio_encodes(), 1);

        srv.recorded.lock().unwrap().clear();
        ws.send(WsMessage::Text(
            json!({
                "type": "response.create",
                "model": "tts-alias",
                "previous_response_id": ws_resp1_id,
                "max_output_tokens": 3,
                "input": "WS turn 2 follow-up"
            })
            .to_string()
            .into(),
        ))
        .await
        .unwrap();
        let mut ws_turn2_cached = 0u64;
        while let Some(Ok(frame)) = ws.next().await {
            if let WsMessage::Text(txt) = frame {
                let ev: Value = serde_json::from_str(&txt).unwrap();
                if matches!(
                    ev["type"].as_str(),
                    Some("response.completed" | "response.incomplete")
                ) {
                    ws_turn2_cached = ev["response"]["usage"]["input_tokens_details"]["cached_tokens"]
                        .as_u64()
                        .unwrap_or(0);
                    break;
                }
            }
        }
        assert!(ws_turn2_cached > 0, "expected WS Turn 2 prefix-cache hit");
        assert_eq!(count_audio_encodes(), 0);
        drop(ws);

        // 5. Anthropic `POST /v1/messages/count_tokens` and `POST /v1/messages` with native `type: "audio"`.
        let anth_req = json!({
            "model": "tts-alias",
            "max_tokens": 4,
            "messages": [{
                "role": "user",
                "content": [
                    {
                        "type": "audio",
                        "source": {
                            "type": "base64",
                            "media_type": "audio/wav",
                            "data": wav_b64
                        },
                        "cache_control": {"type": "ephemeral"}
                    },
                    {"type": "text", "text": "Count and answer"}
                ]
            }]
        })
        .to_string();
        let (st_cnt, cnt_hdrs, cnt_body) = http_call(
            srv.addr,
            "POST",
            "/v1/messages/count_tokens",
            &[
                ("Content-Type", "application/json"),
                ("anthropic-version", "2023-06-01"),
            ],
            anth_req.as_bytes(),
        )
        .await;
        assert_eq!(st_cnt, 200, "count_tokens: {}", String::from_utf8_lossy(&cnt_body));
        let cnt_json = parse_http_json(&cnt_hdrs, cnt_body);
        let counted_input = cnt_json["input_tokens"].as_u64().unwrap();
        assert!(counted_input > 12);

        let (st_msg, msg_hdrs, msg_body) = http_call(
            srv.addr,
            "POST",
            "/v1/messages",
            &[
                ("Content-Type", "application/json"),
                ("anthropic-version", "2023-06-01"),
            ],
            anth_req.as_bytes(),
        )
        .await;
        assert_eq!(st_msg, 200, "messages: {}", String::from_utf8_lossy(&msg_body));
        let msg_json = parse_http_json(&msg_hdrs, msg_body);
        let msg_input_total = msg_json["usage"]["input_tokens"].as_u64().unwrap()
            + msg_json["usage"]["cache_read_input_tokens"].as_u64().unwrap_or(0);
        assert_eq!(msg_input_total, counted_input);

        // 6. gRPC `ContinuationService` with `MessagePart.audio_url` (tag 7):
        // - Non-user role and non-WAV URL fail closed with `InvalidArgument`.
        // - `CreateContinuation(prefill: true)` expands soft tokens and encodes audio once, and
        //   `DeleteContinuation(evict_prefix_cache: true)` evicts the `flare-speech-v1:` KV checkpoint.
        {
            use super::super::grpc::{
                ContinuationsGrpc,
                proto::{
                    ConversationMessage, CreateContinuationRequest, DeleteContinuationRequest,
                    MessagePart, Role as ProtoRole, continuation_service_server::ContinuationService,
                    message_part,
                },
            };
            let grpc = ContinuationsGrpc::new(srv.state.clone());

            let bad_role = grpc
                .create_continuation(tonic::Request::new(CreateContinuationRequest {
                    messages: vec![ConversationMessage {
                        role: ProtoRole::Assistant as i32,
                        parts: vec![MessagePart {
                            part: Some(message_part::Part::AudioUrl(format!(
                                "data:audio/wav;base64,{wav_b64}"
                            ))),
                        }],
                        phase: String::new(),
                    }],
                    prefill: false,
                    ..Default::default()
                }))
                .await
                .unwrap_err();
            assert_eq!(bad_role.code(), tonic::Code::InvalidArgument);

            let (rst_st2, _, _) = http_call(srv.addr, "POST", "/v1/cache/reset", &[], &[]).await;
            assert_eq!(rst_st2, 200);
            srv.recorded.lock().unwrap().clear();
            let created = grpc
                .create_continuation(tonic::Request::new(CreateContinuationRequest {
                    messages: vec![ConversationMessage {
                        role: ProtoRole::User as i32,
                        parts: vec![
                            MessagePart {
                                part: Some(message_part::Part::AudioUrl(format!(
                                    "data:audio/wav;base64,{wav_b64}"
                                ))),
                            },
                            MessagePart {
                                part: Some(message_part::Part::Text("gRPC audio anchor".into())),
                            },
                        ],
                        phase: String::new(),
                    }],
                    prefill: true,
                    ..Default::default()
                }))
                .await
                .expect("gRPC CreateContinuation with audio_url")
                .into_inner();
            assert!(created.consumed_tokens > 12);
            assert_eq!(count_audio_encodes(), 1);

            // Second gRPC prefill sharing the same audio prefix hits the speech-salted KV cache
            // and skips redundant `AudioEncode`.
            srv.recorded.lock().unwrap().clear();
            let cached_followup = grpc
                .create_continuation(tonic::Request::new(CreateContinuationRequest {
                    messages: vec![
                        ConversationMessage {
                            role: ProtoRole::User as i32,
                            parts: vec![
                                MessagePart {
                                    part: Some(message_part::Part::AudioUrl(format!(
                                        "data:audio/wav;base64,{wav_b64}"
                                    ))),
                                },
                                MessagePart {
                                    part: Some(message_part::Part::Text(
                                        "gRPC audio anchor".into(),
                                    )),
                                },
                            ],
                            phase: String::new(),
                        },
                        ConversationMessage {
                            role: ProtoRole::Assistant as i32,
                            parts: vec![MessagePart {
                                part: Some(message_part::Part::Text("Acknowledged.".into())),
                            }],
                            phase: String::new(),
                        },
                        ConversationMessage {
                            role: ProtoRole::User as i32,
                            parts: vec![MessagePart {
                                part: Some(message_part::Part::Text("Next turn.".into())),
                            }],
                            phase: String::new(),
                        },
                    ],
                    prefill: true,
                    ..Default::default()
                }))
                .await
                .expect("gRPC follow-up CreateContinuation")
                .into_inner();
            assert_eq!(count_audio_encodes(), 0);

            let _ = grpc
                .delete_continuation(tonic::Request::new(DeleteContinuationRequest {
                    continuation_id: cached_followup.continuation_id,
                    evict_prefix_cache: true,
                    evict_stop_continuation_id: created.continuation_id.clone(),
                }))
                .await
                .unwrap();

            let deleted = grpc
                .delete_continuation(tonic::Request::new(DeleteContinuationRequest {
                    continuation_id: created.continuation_id,
                    evict_prefix_cache: true,
                    evict_stop_continuation_id: String::new(),
                }))
                .await
                .unwrap()
                .into_inner();
            assert!(deleted.deleted);
            assert!(
                deleted.evicted_checkpoints >= 1,
                "expected speech-salted KV checkpoint eviction, got {deleted:?}"
            );
        }

        srv.shutdown();

        // Also verify `ContinuationService::CreateContinuation(prefill: false)` rejects `audio_url`
        // with `FailedPrecondition` when the loaded core does not support chat `input_audio`.
        {
            use super::super::grpc::{
                ContinuationsGrpc,
                proto::{
                    ConversationMessage, CreateContinuationRequest, MessagePart,
                    Role as ProtoRole, continuation_service_server::ContinuationService,
                    message_part,
                },
            };
            let (mut no_chat_manifest, mut no_chat_cfg) = asr_manifest_and_config(
                false,
                256,
                TranscriptionFrontendContract {
                    prompt_template: "audio:{{ audio_samples }}".into(),
                    translation_prompt_template: String::new(),
                    languages: vec!["en".into()],
                    default_language: "en".into(),
                    default_max_tokens_per_second: 8,
                    default_max_tokens_offset: 8,
                },
            );
            no_chat_cfg.contract.audio_input.feature_slots = 0;
            no_chat_cfg.contract.audio_input.max_samples = 0;
            no_chat_cfg.contract.audio_input.sample_rate = 0;
            no_chat_cfg.contract.audio_input.channels = 0;
            no_chat_cfg.contract.frontend.transcription = None;
            no_chat_cfg.contract.frontend.assistant_marker = "<|assistant|>".into();
            no_chat_cfg
                .contract
                .graphs
                .retain(|g| g.kind != crate::model::contract::GraphOperation::AudioEncode);
            for g in &mut no_chat_cfg.contract.graphs {
                g.inputs.retain(|b| {
                    !matches!(
                        b.source,
                        crate::model::contract::ValueSource::AudioFeatureSlot
                            | crate::model::contract::ValueSource::LanguageIndex
                    )
                });
            }
            no_chat_manifest
                .graphs
                .retain(|g| g.kind != GraphKind::AudioEncode);
            for (i, g) in no_chat_manifest.graphs.iter_mut().enumerate() {
                g.handle = i + 1;
                g.input_bindings.retain(|b| {
                    b.buffer_name != "audio_feature_slots" && b.buffer_name != "language_indices"
                });
            }
            let text_only_srv =
                AudioTestServer::start_with_config(no_chat_manifest, no_chat_cfg, 16, 65536, 2)
                    .await;
            let grpc = ContinuationsGrpc::new(text_only_srv.state.clone());
            let err = grpc
                .create_continuation(tonic::Request::new(CreateContinuationRequest {
                    messages: vec![ConversationMessage {
                        role: ProtoRole::User as i32,
                        parts: vec![MessagePart {
                            part: Some(message_part::Part::AudioUrl(format!(
                                "data:audio/wav;base64,{wav_b64}"
                            ))),
                        }],
                        phase: String::new(),
                    }],
                    prefill: false,
                    ..Default::default()
                }))
                .await
                .unwrap_err();
            assert_eq!(err.code(), tonic::Code::FailedPrecondition);
            text_only_srv.shutdown();
        }
    }
}
