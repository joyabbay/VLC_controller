use std::collections::VecDeque;
use std::time::Instant;

use anyhow::Context;
use sherpa_onnx::{
    KeywordResult, KeywordSpotter, KeywordSpotterConfig, OfflineRecognizer,
    OfflineRecognizerConfig, OfflineSenseVoiceModelConfig, OnlineStream, VadModelConfig,
    VoiceActivityDetector,
};
use tokio::sync::mpsc;

use crate::audio::resample::StreamingResampler;
use crate::command::VlcCommand;
use crate::constants::{asr, audio, kws, vad};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PipelineState {
    Capturing,
    Listening,
}

pub struct AudioConsumer {
    rx: crossbeam_channel::Receiver<Vec<f32>>,
    resampler: StreamingResampler,
    kws: KeywordSpotter,
    input_accum: Vec<f32>,
    kws_stream: OnlineStream,
    kws_samples_fed: usize,
    cooldown_samples_remaining: usize,
    state: PipelineState,
    vad: VoiceActivityDetector,
    vad_accum: Vec<f32>,
    pre_buffer: VecDeque<Vec<f32>>,

    // ASR capture state (SenseVoice offline recognizer run once per command)
    asr_recognizer: OfflineRecognizer,
    asr_samples: Vec<f32>,
    asr_heard_speech: bool,
    asr_silent_samples: usize,
    asr_captured_samples: usize,
    last_transcript: String,
}

impl AudioConsumer {
    fn init_kws_model() -> KeywordSpotterConfig {
        let mut config = KeywordSpotterConfig::default();

        config.model_config.transducer.encoder =
            Some(format!("{}/{}", kws::MODEL_DIR, kws::ENCODER_FILE));
        config.model_config.transducer.decoder =
            Some(format!("{}/{}", kws::MODEL_DIR, kws::DECODER_FILE));
        config.model_config.transducer.joiner =
            Some(format!("{}/{}", kws::MODEL_DIR, kws::JOINER_FILE));
        config.model_config.tokens = Some(format!("{}/{}", kws::MODEL_DIR, kws::TOKENS_FILE));
        config.model_config.provider = Some(kws::PROVIDER.to_string());
        config.model_config.num_threads = kws::NUM_THREADS;
        config.keywords_threshold = kws::KEYWORDS_THRESHOLD;
        config.keywords_file = Some(format!("{}/{}", kws::MODEL_DIR, kws::KEYWORDS_FILE));
        config
    }

    fn init_asr_model() -> OfflineRecognizerConfig {
        let mut config = OfflineRecognizerConfig::default();

        config.feat_config.sample_rate = audio::TARGET_SAMPLE_RATE as i32;
        config.feat_config.feature_dim = asr::FEATURE_DIM;
        config.model_config.sense_voice = OfflineSenseVoiceModelConfig {
            model: Some(format!("{}/{}", asr::MODEL_DIR, asr::MODEL_FILE)),
            language: Some(asr::LANGUAGE.to_string()),
            use_itn: asr::USE_ITN,
        };
        config.model_config.tokens = Some(format!("{}/{}", asr::MODEL_DIR, asr::TOKENS_FILE));
        config.model_config.provider = Some(asr::PROVIDER.to_string());
        config.model_config.num_threads = asr::NUM_THREADS;
        config.decoding_method = Some(asr::DECODING_METHOD.to_string());
        config
    }

    fn init_vad_model() -> VadModelConfig {
        let mut config = VadModelConfig::default();

        config.silero_vad.model = Some(format!("{}/{}", vad::MODEL_DIR, vad::MODEL_FILE));
        config.silero_vad.threshold = vad::THRESHOLD;
        config.silero_vad.min_silence_duration = vad::MIN_SILENCE_DURATION;
        config.silero_vad.min_speech_duration = vad::MIN_SPEECH_DURATION;
        config.silero_vad.max_speech_duration = vad::MAX_SPEECH_DURATION;
        config.silero_vad.window_size = vad::WINDOW_SIZE;
        config.sample_rate = audio::TARGET_SAMPLE_RATE as i32;
        config.num_threads = vad::NUM_THREADS;
        config.provider = Some(vad::PROVIDER.to_string());
        config
    }

    pub fn init(
        rx: crossbeam_channel::Receiver<Vec<f32>>,
        sample_rate: u32,
    ) -> anyhow::Result<Self> {
        let kws_config = Self::init_kws_model();
        let kws =
            KeywordSpotter::create(&kws_config).context("Failed to create keyword spotter")?;
        let kws_stream = kws.create_stream();

        let asr_config = Self::init_asr_model();
        let asr_recognizer =
            OfflineRecognizer::create(&asr_config).context("Failed to create ASR recognizer")?;

        let vad_config = Self::init_vad_model();
        let vad = VoiceActivityDetector::create(&vad_config, vad::BUFFER_SIZE_SECONDS)
            .context("Failed to create voice activity detector")?;

        Ok(Self {
            rx,
            resampler: StreamingResampler::new(sample_rate)?,
            kws,
            input_accum: Vec::new(),
            kws_stream,
            kws_samples_fed: 0,
            cooldown_samples_remaining: 0,
            state: PipelineState::Listening,
            vad,
            vad_accum: Vec::new(),
            pre_buffer: VecDeque::with_capacity(asr::PRE_BUFFER_CHUNKS),
            asr_recognizer,
            asr_samples: Vec::new(),
            asr_heard_speech: false,
            asr_silent_samples: 0,
            asr_captured_samples: 0,
            last_transcript: String::new(),
        })
    }

    /// Discards any audio chunks already queued in `self.rx` (for example,
    /// stale startup audio accumulated while ONNX models were loading).
    pub fn drain_pending(&self) -> usize {
        let mut drained = 0;
        while self.rx.try_recv().is_ok() {
            drained += 1;
        }
        drained
    }

    pub fn run(&mut self, tx: mpsc::Sender<VlcCommand>) -> anyhow::Result<()> {
        loop {
            let chunk = self.rx.recv()?;

            let resampled = self.resampler.process_chunk(&chunk)?;
            self.input_accum.extend_from_slice(&resampled);

            while self.input_accum.len() >= kws::CHUNK_SAMPLES {
                let chunk: Vec<f32> = self.input_accum.drain(..kws::CHUNK_SAMPLES).collect();
                match self.state {
                    PipelineState::Listening => self.process_listening(&chunk),
                    PipelineState::Capturing => self.process_capturing(&chunk, &tx),
                }
            }
        }
    }

    /// Feeds one 32 ms (512-sample) chunk to the keyword spotter and switches to
    /// `Capturing` when a wake word is detected outside the post-capture cool-down.
    fn process_listening(&mut self, chunk: &[f32]) {
        self.cooldown_samples_remaining =
            self.cooldown_samples_remaining.saturating_sub(chunk.len());

        if self.pre_buffer.len() >= asr::PRE_BUFFER_CHUNKS {
            self.pre_buffer.pop_front();
        }
        self.pre_buffer.push_back(chunk.to_vec());

        // `chunk` was resampled to 16 kHz; tell sherpa the rate of the data we
        // are actually handing it, not the device rate.
        self.kws_stream
            .accept_waveform(audio::TARGET_SAMPLE_RATE as i32, chunk);
        self.kws_samples_fed += chunk.len();
        while self.kws.is_ready(&self.kws_stream) {
            self.kws.decode(&self.kws_stream);
        }

        let Some(result) = self.kws.get_result(&self.kws_stream) else {
            return;
        };
        if result.keyword.is_empty() {
            return;
        }

        let tail_samples = self.post_wake_word_samples(&result);
        self.reset_kws_stream();
        if self.cooldown_samples_remaining == 0 {
            tracing::info!("Detected: {}", result.keyword);
            self.start_capture_with_tail(Some(tail_samples));
        }
    }

    /// Recreates a fresh keyword stream and zeroes `kws_samples_fed` together so
    /// `kws_samples_fed` and `KeywordResult` timestamps remain 0-aligned across
    /// arbitrary numbers of detections and state transitions.
    fn reset_kws_stream(&mut self) {
        self.kws_stream = self.kws.create_stream();
        self.kws_samples_fed = 0;
    }

    /// Computes how many buffered samples at the tail of `pre_buffer` occurred
    /// strictly *after* the detected wake word finished, avoiding prepending
    /// the wake word itself into SenseVoice or VAD.
    fn post_wake_word_samples(&self, result: &KeywordResult) -> usize {
        let now_secs = self.kws_samples_fed as f32 / audio::TARGET_SAMPLE_RATE as f32;
        let last_token_secs = result.timestamps.last().copied().unwrap_or(result.start_time);
        let kw_end_secs = result.start_time + last_token_secs;
        let post_secs = (now_secs - (kw_end_secs + kws::WAKE_WORD_TAIL_GUARD_SECS)).max(0.0);
        (post_secs * audio::TARGET_SAMPLE_RATE as f32).round() as usize
    }

    /// Transition: Listening → Capturing (retaining all buffered pre-roll if called directly).
    #[cfg(test)]
    fn start_capture(&mut self) {
        self.start_capture_with_tail(None);
    }

    /// Transition: Listening → Capturing, keeping at most `max_tail_samples`
    /// from the end of `pre_buffer`. Only sets `asr_heard_speech = true` if speech
    /// is actively ongoing at the *end* of the tail (co-articulated `"Alexa play"`),
    /// and always starts `asr_silent_samples = 0` so pausing after the wake word
    /// never cuts off capture prematurely.
    fn start_capture_with_tail(&mut self, max_tail_samples: Option<usize>) {
        self.asr_samples.clear();
        self.vad_accum.clear();
        self.asr_heard_speech = false;
        self.asr_silent_samples = 0;
        self.asr_captured_samples = 0;
        self.vad.reset();

        let pre_total: usize = self.pre_buffer.iter().map(Vec::len).sum();
        let mut flat_pre = Vec::with_capacity(pre_total);
        for buffered in self.pre_buffer.drain(..) {
            flat_pre.extend_from_slice(&buffered);
        }

        let tail = match max_tail_samples {
            Some(limit) => {
                let keep = limit.min(flat_pre.len());
                &flat_pre[flat_pre.len() - keep..]
            }
            None => &flat_pre[..],
        };

        if !tail.is_empty() {
            self.asr_samples.extend_from_slice(tail);
            let speech_active_at_end = self.feed_vad_tail(tail);
            self.asr_heard_speech = speech_active_at_end;
            self.asr_silent_samples = 0;
            self.asr_captured_samples = if speech_active_at_end { tail.len() } else { 0 };
        }

        self.state = PipelineState::Capturing;
        tracing::debug!(
            pre_samples = tail.len(),
            heard_in_tail = self.asr_heard_speech,
            "Entering capture"
        );
    }

    /// Runs Silero VAD across `tail` and returns whether speech is actively
    /// detected on the final 512-sample window of `tail`.
    fn feed_vad_tail(&mut self, samples: &[f32]) -> bool {
        let vad_window = vad::WINDOW_SIZE as usize;
        self.vad_accum.extend_from_slice(samples);
        let full_len = (self.vad_accum.len() / vad_window) * vad_window;
        let mut last_detected = false;
        if full_len > 0 {
            let mut idx = 0;
            while idx < full_len {
                let window = &self.vad_accum[idx..idx + vad_window];
                self.vad.accept_waveform(window);
                last_detected = self.vad.detected();
                self.vad.clear();
                idx += vad_window;
            }
            self.vad_accum.drain(..full_len);
        }
        last_detected
    }

    /// Feeds samples into Silero VAD in 512-sample windows and updates
    /// sample-accurate speech/silence counters. Fast-paths exact 512-sample chunks
    /// with zero heap allocations.
    fn feed_vad_and_update_silence(&mut self, samples: &[f32]) -> bool {
        let vad_window = vad::WINDOW_SIZE as usize;
        if self.vad_accum.is_empty() && samples.len() == vad_window {
            return self.process_vad_window(samples);
        }

        self.vad_accum.extend_from_slice(samples);
        let mut any_speech = false;
        let full_len = (self.vad_accum.len() / vad_window) * vad_window;
        if full_len > 0 {
            let mut idx = 0;
            while idx < full_len {
                let window = &self.vad_accum[idx..idx + vad_window];
                self.vad.accept_waveform(window);
                let detected = self.vad.detected();
                self.vad.clear();
                if detected {
                    any_speech = true;
                    self.asr_heard_speech = true;
                    self.asr_silent_samples = 0;
                } else {
                    self.asr_silent_samples += vad_window;
                }
                idx += vad_window;
            }
            self.vad_accum.drain(..full_len);
        }
        any_speech
    }

    fn process_vad_window(&mut self, window: &[f32]) -> bool {
        self.vad.accept_waveform(window);
        let detected = self.vad.detected();
        // We only need the live speech flag, not the queued speech segments.
        self.vad.clear();
        if detected {
            self.asr_heard_speech = true;
            self.asr_silent_samples = 0;
        } else {
            self.asr_silent_samples += window.len();
        }
        detected
    }

    /// Buffers 32 ms chunks while Silero VAD tracks speech in sample-accurate time,
    /// then runs one SenseVoice offline decode pass when sustained silence or max duration hits.
    fn process_capturing(&mut self, chunk: &[f32], tx: &mpsc::Sender<VlcCommand>) {
        self.asr_samples.extend_from_slice(chunk);
        self.asr_captured_samples += chunk.len();

        let is_speech = self.feed_vad_and_update_silence(chunk);

        let peak = chunk.iter().fold(0.0_f32, |acc, &s| acc.max(s.abs()));
        tracing::debug!(
            is_speech,
            heard_speech = self.asr_heard_speech,
            peak,
            silent_samples = self.asr_silent_samples,
            buffered_samples = self.asr_samples.len(),
            "Capture chunk"
        );

        let silence_limit = if self.asr_heard_speech {
            asr::SILENCE_TIMEOUT_SAMPLES
        } else {
            asr::INITIAL_SPEECH_TIMEOUT_SAMPLES
        };
        let silence_done = self.asr_silent_samples >= silence_limit;
        let timed_out = self.asr_captured_samples >= asr::MAX_CAPTURE_SAMPLES;

        if silence_done || timed_out {
            let text = if self.asr_heard_speech {
                self.transcribe_captured()
            } else {
                String::new()
            };

            tracing::debug!(
                silence_done,
                timed_out,
                text = %text,
                "End of command capture"
            );
            if !text.is_empty() {
                self.dispatch(&text, tx);
            }
            self.last_transcript = text;
            self.finish_capture();
        }
    }

    /// Runs a single SenseVoice offline inference pass over `self.asr_samples`.
    fn transcribe_captured(&self) -> String {
        let decode_start = Instant::now();
        let stream = self.asr_recognizer.create_stream();
        stream.accept_waveform(audio::TARGET_SAMPLE_RATE as i32, &self.asr_samples);
        self.asr_recognizer.decode(&stream);
        let text = stream
            .get_result()
            .map(|result| result.text.trim().to_string())
            .unwrap_or_default();
        tracing::debug!(
            decode_ms = decode_start.elapsed().as_millis(),
            samples = self.asr_samples.len(),
            "SenseVoice offline decode complete"
        );
        text
    }

    /// Transition: Capturing → Listening.
    fn finish_capture(&mut self) {
        self.asr_samples.clear();
        self.vad_accum.clear();
        self.pre_buffer.clear();
        self.asr_heard_speech = false;
        self.asr_silent_samples = 0;
        self.asr_captured_samples = 0;
        self.cooldown_samples_remaining = kws::COOL_DOWN_SAMPLES;
        self.vad.reset();
        self.reset_kws_stream();
        self.state = PipelineState::Listening;
        tracing::debug!("Returning to Listening");
    }

    /// Hands a recognized command off for execution.
    fn dispatch(&self, text: &str, tx: &mpsc::Sender<VlcCommand>) {
        tracing::info!("Command: {text}");
        if let Some(command) = VlcCommand::from_speech(text) {
            if let Err(err) = tx.blocking_send(command) {
                tracing::warn!("Failed to send command to VLC: {err}");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn audio_consumer_init_succeeds_for_common_rates() -> anyhow::Result<()> {
        for rate in [16_000_u32, 44_100, 48_000] {
            let (_tx, rx) = crossbeam_channel::bounded::<Vec<f32>>(4);
            let _consumer = AudioConsumer::init(rx, rate)?;
        }
        Ok(())
    }

    #[test]
    fn capture_returns_to_listening_within_initial_speech_timeout() -> anyhow::Result<()> {
        let (_tx, rx) = crossbeam_channel::bounded::<Vec<f32>>(1);
        let (cmd_tx, _cmd_rx) = mpsc::channel(4);
        let mut consumer = AudioConsumer::init(rx, 16_000)?;

        consumer.start_capture();
        assert_eq!(consumer.state, PipelineState::Capturing);
        assert_eq!(consumer.asr_captured_samples, 0);

        // Silence never counts as speech, so capture must end once
        // INITIAL_SPEECH_TIMEOUT_SAMPLES worth of silent audio has been fed
        // (well before MAX_CAPTURE_SAMPLES) without invoking SenseVoice.
        let initial_timeout_chunks =
            asr::INITIAL_SPEECH_TIMEOUT_SAMPLES.div_ceil(kws::CHUNK_SAMPLES);
        let silence = vec![0.0_f32; kws::CHUNK_SAMPLES];
        let mut fed_chunks = 0;
        for _ in 0..initial_timeout_chunks {
            if consumer.state == PipelineState::Listening {
                break;
            }
            consumer.process_capturing(&silence, &cmd_tx);
            fed_chunks += 1;
        }

        assert_eq!(consumer.state, PipelineState::Listening);
        assert_eq!(fed_chunks, initial_timeout_chunks);
        assert!(consumer.asr_samples.is_empty());
        assert!(consumer.last_transcript.is_empty());
        Ok(())
    }

    #[test]
    fn capture_detects_speech_and_transcribes_wav_fixture() -> anyhow::Result<()> {
        let wav_path = format!("{}/test_wavs/en.wav", asr::MODEL_DIR);
        let (samples, sample_rate) = crate::audio::format::read_wav_mono_f32(&wav_path)?;
        let mut resampler = StreamingResampler::new(sample_rate)?;
        let mut resampled = resampler.process_chunk(&samples)?;
        resampled.extend(resampler.flush()?);

        let (_tx, rx) = crossbeam_channel::bounded::<Vec<f32>>(1);
        let (cmd_tx, _cmd_rx) = mpsc::channel(4);
        let mut consumer = AudioConsumer::init(rx, sample_rate)?;

        consumer.start_capture();
        // Feed 3 seconds of audio (en.wav starts speaking around 1.1s and is mid-sentence at 3.0s).
        let three_sec_chunks = (3 * audio::TARGET_SAMPLE_RATE) / kws::CHUNK_SAMPLES;
        for chunk in resampled.chunks_exact(kws::CHUNK_SAMPLES).take(three_sec_chunks) {
            consumer.process_capturing(chunk, &cmd_tx);
        }

        assert!(
            consumer.asr_heard_speech,
            "expected VAD to detect speech on en.wav"
        );
        let transcript = consumer.transcribe_captured();
        assert!(
            !transcript.is_empty(),
            "expected SenseVoice to produce non-empty transcript on en.wav"
        );
        Ok(())
    }

    #[test]
    fn rolling_pre_buffer_recovers_words_after_wake_word() -> anyhow::Result<()> {
        let path = format!("{}/test_wavs/2_keyword_once.wav", kws::MODEL_DIR);
        let (samples, sample_rate) = crate::audio::format::read_wav_mono_f32(&path)?;
        let mut resampler = StreamingResampler::new(sample_rate)?;
        let mut resampled = Vec::new();
        for chunk in samples.chunks(1024) {
            resampled.extend(resampler.process_chunk(chunk)?);
        }
        resampled.extend(resampler.flush()?);

        let (_tx, rx) = crossbeam_channel::bounded::<Vec<f32>>(1);
        let (cmd_tx, _cmd_rx) = mpsc::channel(4);
        let mut consumer = AudioConsumer::init(rx, sample_rate)?;

        for chunk in resampled.chunks_exact(kws::CHUNK_SAMPLES) {
            match consumer.state {
                PipelineState::Listening => consumer.process_listening(chunk),
                PipelineState::Capturing => consumer.process_capturing(chunk, &cmd_tx),
            }
        }

        let transcript = if consumer.state == PipelineState::Capturing {
            consumer.transcribe_captured()
        } else {
            consumer.last_transcript.clone()
        }
        .to_ascii_lowercase();
        println!("Recovered post-wakeword transcript: {transcript:?}");
        assert!(
            transcript.contains("what") && transcript.contains("weather"),
            "expected pre-buffer + SenseVoice to recover 'what ... weather', got: {transcript:?}"
        );
        assert!(
            !transcript.contains("alexa"),
            "expected post-wakeword pre-buffer slicing to exclude 'alexa', got: {transcript:?}"
        );
        Ok(())
    }

    #[test]
    fn subsequent_wake_words_keep_trimmed_pre_buffer_without_drift() -> anyhow::Result<()> {
        let path = format!("{}/test_wavs/3_keyword_multiple.wav", kws::MODEL_DIR);
        let (samples, sample_rate) = crate::audio::format::read_wav_mono_f32(&path)?;
        let mut resampler = StreamingResampler::new(sample_rate)?;
        let mut resampled = resampler.process_chunk(&samples)?;
        resampled.extend(resampler.flush()?);

        let (_tx, rx) = crossbeam_channel::bounded::<Vec<f32>>(1);
        let mut consumer = AudioConsumer::init(rx, sample_rate)?;

        let max_pre_samples = asr::PRE_BUFFER_CHUNKS * kws::CHUNK_SAMPLES;
        let mut entry_tail_lengths = Vec::new();

        for chunk in resampled.chunks_exact(kws::CHUNK_SAMPLES) {
            if consumer.state == PipelineState::Listening {
                consumer.process_listening(chunk);
                if consumer.state == PipelineState::Capturing {
                    assert_eq!(
                        consumer.asr_silent_samples, 0,
                        "capture entry must never pre-load silent_samples"
                    );
                    entry_tail_lengths.push(consumer.asr_samples.len());
                    // Return to Listening immediately (with cooldown cleared) so all 3
                    // wake words in the fixture exercise repeated stream resets.
                    consumer.finish_capture();
                    consumer.cooldown_samples_remaining = 0;
                }
            }
        }

        println!("Multi-wakeword entry pre_samples: {entry_tail_lengths:?}");
        assert!(
            entry_tail_lengths.len() >= 2,
            "expected multiple wake-word detections on 3_keyword_multiple.wav, got: {entry_tail_lengths:?}"
        );
        for &tail_len in &entry_tail_lengths {
            assert!(
                tail_len < max_pre_samples,
                "expected post-wakeword tail ({tail_len}) < full pre-buffer ({max_pre_samples})"
            );
        }
        Ok(())
    }

    #[test]
    fn pause_after_wake_word_does_not_prematurely_end_capture() -> anyhow::Result<()> {
        // Speech early in pre-buffer (e.g. stretched wake-word vowel) followed by
        // 192 ms (6 * 512 samples) of pause must NOT set `asr_heard_speech = true`
        // or carry silent_samples into `Capturing`.
        let wav_path = format!("{}/test_wavs/en.wav", asr::MODEL_DIR);
        let (samples, _) = crate::audio::format::read_wav_mono_f32(&wav_path)?;
        let speech_start = (1.2 * audio::TARGET_SAMPLE_RATE as f32) as usize;

        let (_tx, rx) = crossbeam_channel::bounded::<Vec<f32>>(1);
        let mut consumer = AudioConsumer::init(rx, 16_000)?;

        for i in 0..6 {
            let offset = speech_start + i * kws::CHUNK_SAMPLES;
            consumer
                .pre_buffer
                .push_back(samples[offset..offset + kws::CHUNK_SAMPLES].to_vec());
        }
        for _ in 0..6 {
            consumer
                .pre_buffer
                .push_back(vec![0.0_f32; kws::CHUNK_SAMPLES]);
        }

        consumer.start_capture_with_tail(Some(12 * kws::CHUNK_SAMPLES));
        assert!(
            !consumer.asr_heard_speech,
            "trailing pause at end of pre-buffer must keep asr_heard_speech=false"
        );
        assert_eq!(consumer.asr_silent_samples, 0);
        Ok(())
    }

    #[test]
    fn pre_buffered_command_finishes_on_short_silence_timeout() -> anyhow::Result<()> {
        // Simulate a fast one-breath command ("Alexa pause") where the spoken
        // command already landed inside `pre_buffer` right before KWS fired.
        let wav_path = format!("{}/test_wavs/en.wav", asr::MODEL_DIR);
        let (samples, _) = crate::audio::format::read_wav_mono_f32(&wav_path)?;
        // Slice 384 ms (12 * 512 samples) of active speech from en.wav (1.2s..1.584s).
        let speech_start = (1.2 * audio::TARGET_SAMPLE_RATE as f32) as usize;
        let speech_chunks = 12;

        let (_tx, rx) = crossbeam_channel::bounded::<Vec<f32>>(1);
        let (cmd_tx, _cmd_rx) = mpsc::channel(4);
        let mut consumer = AudioConsumer::init(rx, 16_000)?;

        for i in 0..speech_chunks {
            let offset = speech_start + i * kws::CHUNK_SAMPLES;
            consumer
                .pre_buffer
                .push_back(samples[offset..offset + kws::CHUNK_SAMPLES].to_vec());
        }

        consumer.start_capture_with_tail(Some(speech_chunks * kws::CHUNK_SAMPLES));
        assert!(
            consumer.asr_heard_speech,
            "VAD must mark speech already present in post-wakeword pre-buffer"
        );

        // Feed just enough silence for VAD hysteresis (~100ms) + SILENCE_TIMEOUT (256ms) —
        // far fewer chunks than INITIAL_SPEECH_TIMEOUT (1500ms = 47 chunks).
        let silence = vec![0.0_f32; kws::CHUNK_SAMPLES];
        let mut silent_chunks_needed = 0;
        for _ in 0..20 {
            if consumer.state == PipelineState::Listening {
                break;
            }
            consumer.process_capturing(&silence, &cmd_tx);
            silent_chunks_needed += 1;
        }

        assert_eq!(
            consumer.state,
            PipelineState::Listening,
            "one-breath command should finish on short SILENCE_TIMEOUT, not INITIAL_SPEECH_TIMEOUT"
        );
        assert!(
            silent_chunks_needed <= 14,
            "expected fast endpointing (<= 14 chunks / 448 ms), took {silent_chunks_needed} chunks"
        );
        Ok(())
    }

    #[test]
    fn drain_pending_discards_queued_chunks() -> anyhow::Result<()> {
        let (tx, rx) = crossbeam_channel::bounded::<Vec<f32>>(8);
        for _ in 0..5 {
            tx.send(vec![0.0_f32; 160])?;
        }
        let consumer = AudioConsumer::init(rx, 16_000)?;
        assert_eq!(consumer.drain_pending(), 5);
        assert_eq!(consumer.drain_pending(), 0);
        Ok(())
    }

    #[test]
    fn dispatch_parses_and_sends_command() -> anyhow::Result<()> {
        let (_tx, rx) = crossbeam_channel::bounded::<Vec<f32>>(1);
        let (cmd_tx, mut cmd_rx) = mpsc::channel(4);
        let consumer = AudioConsumer::init(rx, 16_000)?;

        consumer.dispatch("Set volume to 50%.", &cmd_tx);
        assert_eq!(cmd_rx.try_recv().ok(), Some(VlcCommand::SetVolume(128)));

        consumer.dispatch("UNRECOGNIZED GIBBERISH", &cmd_tx);
        assert!(cmd_rx.try_recv().is_err());
        Ok(())
    }

    #[test]
    fn audio_consumer_processes_chunks_and_exits_on_disconnect() -> anyhow::Result<()> {
        let (tx, rx) = crossbeam_channel::bounded::<Vec<f32>>(8);
        let (cmd_tx, _cmd_rx) = mpsc::channel(4);
        let mut consumer = AudioConsumer::init(rx, 48_000)?;

        let handle = std::thread::spawn(move || {
            let result = consumer.run(cmd_tx);
            (result, consumer.input_accum.len())
        });

        // Send ~1 second of synthetic 48 kHz audio in 100 ms chunks so both
        // resampling and KWS decoding execute multiple times.
        let chunk = vec![0.0_f32; 4_800];
        for _ in 0..10 {
            tx.send(chunk.clone())?;
        }
        drop(tx);

        let (result, remaining) = handle.join().expect("consumer thread panicked");
        // `run()` loops on `rx.recv()?`, so channel disconnect terminates it with Err.
        assert!(result.is_err());
        assert!(
            remaining <= kws::CHUNK_SAMPLES,
            "expected remaining buffered samples ({remaining}) <= {}",
            kws::CHUNK_SAMPLES
        );
        Ok(())
    }
}
