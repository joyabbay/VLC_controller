use std::collections::VecDeque;
use std::time::{Duration, Instant};

use anyhow::Context;
use sherpa_onnx::{
    KeywordSpotter, KeywordSpotterConfig, OnlineRecognizer, OnlineRecognizerConfig, OnlineStream,
    VadModelConfig, VoiceActivityDetector,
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
    last_detection: Instant,
    kws_stream: OnlineStream,
    state: PipelineState,
    vad: VoiceActivityDetector,
    vad_accum: Vec<f32>,
    pre_buffer: VecDeque<Vec<f32>>,

    //asr-related variables
    asr_recognizer: OnlineRecognizer,
    asr_stream: Option<OnlineStream>,
    asr_heard_speech: bool,
    asr_last_partial: String,
    asr_silence_start: Option<Instant>,
    asr_total_duration: Duration,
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
        config.keywords_file = Some(format!("{}/{}", kws::MODEL_DIR, kws::KEYWORDS_FILE));
        config
    }

    fn init_asr_model() -> OnlineRecognizerConfig {
        let mut config = OnlineRecognizerConfig::default();

        config.feat_config.sample_rate = audio::TARGET_SAMPLE_RATE as i32;
        config.feat_config.feature_dim = asr::FEATURE_DIM;
        config.model_config.transducer.encoder =
            Some(format!("{}/{}", asr::MODEL_DIR, asr::ENCODER_FILE));
        config.model_config.transducer.decoder =
            Some(format!("{}/{}", asr::MODEL_DIR, asr::DECODER_FILE));
        config.model_config.transducer.joiner =
            Some(format!("{}/{}", asr::MODEL_DIR, asr::JOINER_FILE));
        config.model_config.tokens = Some(format!("{}/{}", asr::MODEL_DIR, asr::TOKENS_FILE));
        config.model_config.provider = Some(asr::PROVIDER.to_string());
        config.model_config.num_threads = asr::NUM_THREADS;
        config.decoding_method = Some(asr::DECODING_METHOD.to_string());
        config.max_active_paths = asr::MAX_ACTIVE_PATHS;
        config.hotwords_file = Some(format!("{}/{}", asr::MODEL_DIR, asr::HOTWORDS_FILE));
        config.hotwords_score = asr::HOTWORDS_SCORE;
        config.enable_endpoint = true;
        config.rule1_min_trailing_silence = asr::RULE1_MIN_TRAILING_SILENCE;
        config.rule2_min_trailing_silence = asr::RULE2_MIN_TRAILING_SILENCE;
        config.rule3_min_utterance_length = asr::RULE3_MIN_UTTERANCE_LENGTH;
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
            OnlineRecognizer::create(&asr_config).context("Failed to create ASR recognizer")?;

        let vad_config = Self::init_vad_model();
        let vad = VoiceActivityDetector::create(&vad_config, vad::BUFFER_SIZE_SECONDS)
            .context("Failed to create voice activity detector")?;

        Ok(Self {
            rx,
            resampler: StreamingResampler::new(sample_rate)?,
            kws,
            input_accum: Vec::new(),
            last_detection: Instant::now(),
            kws_stream,
            state: PipelineState::Listening,
            vad,
            vad_accum: Vec::new(),
            pre_buffer: VecDeque::with_capacity(asr::PRE_BUFFER_CHUNKS),
            asr_recognizer,
            asr_stream: None,
            asr_heard_speech: false,
            asr_last_partial: String::new(),
            asr_silence_start: None,
            asr_total_duration: Duration::ZERO,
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

    /// Feeds one 100 ms chunk to the keyword spotter and switches to
    /// `Capturing` when a wake word is detected outside the cool-down window.
    fn process_listening(&mut self, chunk: &[f32]) {
        if self.pre_buffer.len() >= asr::PRE_BUFFER_CHUNKS {
            self.pre_buffer.pop_front();
        }
        self.pre_buffer.push_back(chunk.to_vec());

        // `chunk` was resampled to 16 kHz; tell sherpa the rate of the data we
        // are actually handing it, not the device rate.
        self.kws_stream
            .accept_waveform(audio::TARGET_SAMPLE_RATE as i32, chunk);
        while self.kws.is_ready(&self.kws_stream) {
            self.kws.decode(&self.kws_stream);
        }

        let Some(result) = self.kws.get_result(&self.kws_stream) else {
            return;
        };
        if result.keyword.is_empty() {
            return;
        }

        self.kws.reset(&self.kws_stream);
        if self.last_detection.elapsed() >= kws::COOL_DOWN_DURATION {
            tracing::info!("Detected: {}", result.keyword);
            self.last_detection = Instant::now();
            self.start_capture();
        }
    }

    /// Transition: Listening → Capturing.
    fn start_capture(&mut self) {
        let stream = self.asr_recognizer.create_stream();
        // Replay the rolling pre-buffer so words spoken immediately after the
        // wake word (during KWS detection latency) are not lost.
        let pre_chunks = self.pre_buffer.len();
        for buffered in self.pre_buffer.drain(..) {
            stream.accept_waveform(audio::TARGET_SAMPLE_RATE as i32, &buffered);
        }
        while self.asr_recognizer.is_ready(&stream) {
            self.asr_recognizer.decode(&stream);
        }
        let pre_partial = self
            .asr_recognizer
            .get_result(&stream)
            .map(|result| result.text.trim().to_string())
            .unwrap_or_default();

        // Only count pre-buffered speech as a heard command if it already parses
        // as a command; a leaked wake word alone should not shorten the initial wait.
        self.asr_heard_speech = VlcCommand::from_speech(&pre_partial).is_some();
        self.asr_last_partial = pre_partial;
        self.asr_stream = Some(stream);
        self.vad_accum.clear();
        self.asr_silence_start = None;
        self.asr_total_duration = Duration::ZERO;
        self.vad.reset();
        self.state = PipelineState::Capturing;
        tracing::debug!(
            pre_chunks,
            pre_partial = %self.asr_last_partial,
            heard_speech = self.asr_heard_speech,
            "Entering capture"
        );
    }

    /// Feeds one 100 ms chunk to the ASR stream and ends the command on
    /// sustained silence, an ASR endpoint, or the max-duration cap.
    fn process_capturing(&mut self, chunk: &[f32], tx: &mpsc::Sender<VlcCommand>) {
        let Some(stream) = self.asr_stream.as_ref() else {
            tracing::warn!("Capturing without an ASR stream; returning to Listening");
            self.finish_capture();
            return;
        };

        stream.accept_waveform(audio::TARGET_SAMPLE_RATE as i32, chunk);
        while self.asr_recognizer.is_ready(stream) {
            self.asr_recognizer.decode(stream);
        }
        let endpoint = self.asr_recognizer.is_endpoint(stream);
        let partial_text = self
            .asr_recognizer
            .get_result(stream)
            .map(|result| result.text.trim().to_string())
            .unwrap_or_default();

        // Silero VAD expects exact `WINDOW_SIZE` (512-sample) slices at 16 kHz.
        self.vad_accum.extend_from_slice(chunk);
        let vad_window = vad::WINDOW_SIZE as usize;
        let mut is_speech = false;
        while self.vad_accum.len() >= vad_window {
            let window: Vec<f32> = self.vad_accum.drain(..vad_window).collect();
            self.vad.accept_waveform(&window);
            if self.vad.detected() {
                is_speech = true;
            }
            // We only need the live speech flag, not the queued speech segments.
            self.vad.clear();
        }

        let partial_grew = !partial_text.is_empty() && partial_text != self.asr_last_partial;
        if partial_grew {
            self.asr_last_partial = partial_text.clone();
        }
        let parsed_partial = VlcCommand::from_speech(&partial_text);

        let peak = chunk.iter().fold(0.0_f32, |acc, &s| acc.max(s.abs()));
        tracing::debug!(
            is_speech,
            heard_speech = self.asr_heard_speech,
            peak,
            partial = %partial_text,
            "Capture chunk"
        );

        self.asr_total_duration += kws::CHUNK_DURATION;

        // Only reset the silence timer on actual VAD speech — or on the first
        // ASR transcript growth if VAD missed speech. Delayed ASR updates after
        // the user already stopped speaking must not restart the silence countdown.
        let reset_silence = is_speech || (partial_grew && !self.asr_heard_speech);
        let mut early_dispatch = false;
        let silence_done = if reset_silence {
            self.asr_heard_speech = true;
            self.asr_silence_start = None;
            false
        } else {
            let start = *self.asr_silence_start.get_or_insert_with(Instant::now);
            let elapsed = start.elapsed();
            if self.asr_heard_speech
                && parsed_partial
                    .as_ref()
                    .is_some_and(Self::is_early_dispatchable)
                && elapsed >= asr::EARLY_DISPATCH_SILENCE
            {
                early_dispatch = true;
                true
            } else {
                let timeout = if self.asr_heard_speech {
                    asr::SILENCE_TIMEOUT
                } else {
                    asr::INITIAL_SPEECH_TIMEOUT
                };
                elapsed >= timeout
            }
        };
        let timed_out = self.asr_total_duration >= asr::MAX_CAPTURE_DURATION;

        if silence_done || endpoint || timed_out {
            let text = if early_dispatch {
                partial_text
            } else {
                // Feed trailing silence so streaming Zipformer flushes right-context
                // frames for short utterances before `input_finished()`.
                let tail_padding = vec![0.0_f32; asr::TAIL_PADDING_SAMPLES];
                stream.accept_waveform(audio::TARGET_SAMPLE_RATE as i32, &tail_padding);
                stream.input_finished();
                while self.asr_recognizer.is_ready(stream) {
                    self.asr_recognizer.decode(stream);
                }
                self.asr_recognizer
                    .get_result(stream)
                    .map(|result| result.text.trim().to_string())
                    .unwrap_or_default()
            };

            tracing::debug!(
                silence_done,
                early_dispatch,
                endpoint,
                timed_out,
                text = %text,
                "End of command capture"
            );
            if !text.is_empty() {
                self.dispatch(&text, tx);
            }
            self.finish_capture();
        }
    }

    /// Commands that are complete on their own and cannot be extended by
    /// trailing words (unlike `"play next"`, `"full screen off"`, `"volume 50"`,
    /// or `"seek 1 minute 30"`).
    fn is_early_dispatchable(cmd: &VlcCommand) -> bool {
        matches!(
            cmd,
            VlcCommand::Pause
                | VlcCommand::Next
                | VlcCommand::Previous
                | VlcCommand::VolumeUp
                | VlcCommand::VolumeDown
                | VlcCommand::SetVolume(0)
                | VlcCommand::FullScreen(false)
                | VlcCommand::Faster
                | VlcCommand::Slower
                | VlcCommand::NormalSpeed
        )
    }

    /// Transition: Capturing → Listening.
    fn finish_capture(&mut self) {
        self.asr_stream = None;
        self.vad_accum.clear();
        self.pre_buffer.clear();
        self.asr_heard_speech = false;
        self.asr_last_partial.clear();
        self.asr_silence_start = None;
        self.vad.reset();
        self.kws.reset(&self.kws_stream);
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
    fn capture_returns_to_listening_within_max_duration() -> anyhow::Result<()> {
        let (_tx, rx) = crossbeam_channel::bounded::<Vec<f32>>(1);
        let (cmd_tx, _cmd_rx) = mpsc::channel(4);
        let mut consumer = AudioConsumer::init(rx, 16_000)?;

        consumer.start_capture();
        assert_eq!(consumer.state, PipelineState::Capturing);
        assert!(consumer.asr_stream.is_some());
        assert_eq!(consumer.asr_total_duration, Duration::ZERO);

        // Silence never counts as speech, so capture must end at the latest
        // once MAX_CAPTURE_DURATION worth of audio has been fed.
        let max_chunks =
            (asr::MAX_CAPTURE_DURATION.as_millis() / kws::CHUNK_DURATION.as_millis()) as usize;
        let silence = vec![0.0_f32; kws::CHUNK_SAMPLES];
        for _ in 0..max_chunks {
            if consumer.state == PipelineState::Listening {
                break;
            }
            consumer.process_capturing(&silence, &cmd_tx);
        }

        assert_eq!(consumer.state, PipelineState::Listening);
        assert!(consumer.asr_stream.is_none());
        Ok(())
    }

    #[test]
    fn capture_detects_speech_and_transcribes_wav_fixture() -> anyhow::Result<()> {
        let wav_path = format!("{}/test_wavs/0.wav", asr::MODEL_DIR);
        let (samples, sample_rate) = crate::audio::format::read_wav_mono_f32(&wav_path)?;
        assert_eq!(sample_rate as usize, audio::TARGET_SAMPLE_RATE);

        let (_tx, rx) = crossbeam_channel::bounded::<Vec<f32>>(1);
        let (cmd_tx, _cmd_rx) = mpsc::channel(4);
        let mut consumer = AudioConsumer::init(rx, sample_rate)?;

        consumer.start_capture();
        let mut saw_speech = false;
        let mut saw_partial = false;
        for chunk in samples.chunks_exact(kws::CHUNK_SAMPLES).take(30) {
            if consumer.state == PipelineState::Listening {
                break;
            }
            consumer.process_capturing(chunk, &cmd_tx);
            if consumer.asr_heard_speech {
                saw_speech = true;
            }
            if !consumer.asr_last_partial.is_empty() {
                saw_partial = true;
            }
        }

        assert!(saw_speech, "expected VAD/ASR to detect speech on 0.wav");
        assert!(
            saw_partial,
            "expected ASR to produce non-empty partial transcript on 0.wav"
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
        resampled.extend(vec![0.0_f32; audio::TARGET_SAMPLE_RATE * 3 / 2]);

        let (_tx, rx) = crossbeam_channel::bounded::<Vec<f32>>(1);
        let (cmd_tx, _cmd_rx) = mpsc::channel(4);
        let mut consumer = AudioConsumer::init(rx, sample_rate)?;
        consumer.last_detection = Instant::now() - kws::COOL_DOWN_DURATION * 2;

        let mut best_partial = String::new();
        for chunk in resampled.chunks_exact(kws::CHUNK_SAMPLES) {
            match consumer.state {
                PipelineState::Listening => consumer.process_listening(chunk),
                PipelineState::Capturing => {
                    consumer.process_capturing(chunk, &cmd_tx);
                    if consumer.asr_last_partial.len() > best_partial.len() {
                        best_partial = consumer.asr_last_partial.clone();
                    }
                }
            }
        }

        // Without the pre-buffer, KWS latency drops "WHAT IS" from
        // "ALEXA WHAT IS THE WEATHER FORECAST FOR TO DAY".
        assert!(
            best_partial.contains("WHAT") && best_partial.contains("WEATHER"),
            "expected pre-buffer to recover 'WHAT ... WEATHER', got: {best_partial:?}"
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
    fn early_dispatch_skips_prefix_ambiguous_commands() {
        assert!(AudioConsumer::is_early_dispatchable(&VlcCommand::Pause));
        assert!(AudioConsumer::is_early_dispatchable(&VlcCommand::VolumeUp));
        assert!(AudioConsumer::is_early_dispatchable(&VlcCommand::SetVolume(
            0
        )));
        assert!(AudioConsumer::is_early_dispatchable(
            &VlcCommand::FullScreen(false)
        ));

        assert!(!AudioConsumer::is_early_dispatchable(&VlcCommand::Play));
        assert!(!AudioConsumer::is_early_dispatchable(
            &VlcCommand::FullScreen(true)
        ));
        assert!(!AudioConsumer::is_early_dispatchable(
            &VlcCommand::SetVolume(128)
        ));
        assert!(!AudioConsumer::is_early_dispatchable(&VlcCommand::Seek(30)));
        assert!(!AudioConsumer::is_early_dispatchable(&VlcCommand::Quit));
    }

    #[test]
    fn dispatch_parses_and_sends_command() -> anyhow::Result<()> {
        let (_tx, rx) = crossbeam_channel::bounded::<Vec<f32>>(1);
        let (cmd_tx, mut cmd_rx) = mpsc::channel(4);
        let consumer = AudioConsumer::init(rx, 16_000)?;

        consumer.dispatch("SET VOLUME TO FIFTY PERCENT", &cmd_tx);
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
