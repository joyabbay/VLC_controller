use std::time::{Duration, Instant};

use anyhow::Context;
use sherpa_onnx::{
    KeywordSpotter, KeywordSpotterConfig, OnlineRecognizer, OnlineRecognizerConfig, OnlineStream,
    VadModelConfig, VoiceActivityDetector,
};

use crate::audio::resample::StreamingResampler;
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

    //asr-related variables
    asr_recognizer: OnlineRecognizer,
    asr_stream: Option<OnlineStream>,
    asr_buffer: Vec<f32>,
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
            asr_recognizer,
            asr_stream: None,
            asr_buffer: Vec::new(),
            asr_silence_start: None,
            asr_total_duration: Duration::ZERO,
        })
    }

    pub fn run(&mut self) -> anyhow::Result<()> {
        loop {
            let chunk = self.rx.recv()?;

            let resampled = self.resampler.process_chunk(&chunk)?;
            self.input_accum.extend_from_slice(&resampled);

            while self.input_accum.len() >= kws::CHUNK_SAMPLES {
                let chunk: Vec<f32> = self.input_accum.drain(..kws::CHUNK_SAMPLES).collect();
                match self.state {
                    PipelineState::Listening => self.process_listening(&chunk),
                    PipelineState::Capturing => self.process_capturing(&chunk),
                }
            }
        }
    }

    /// Feeds one 100 ms chunk to the keyword spotter and switches to
    /// `Capturing` when a wake word is detected outside the cool-down window.
    fn process_listening(&mut self, chunk: &[f32]) {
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
        self.asr_stream = Some(self.asr_recognizer.create_stream());
        self.asr_buffer.clear();
        self.asr_silence_start = None;
        self.asr_total_duration = Duration::ZERO;
        self.vad.reset();
        self.state = PipelineState::Capturing;
    }

    /// Feeds one 100 ms chunk to the ASR stream and ends the command on
    /// sustained silence, an ASR endpoint, or the max-duration cap.
    fn process_capturing(&mut self, chunk: &[f32]) {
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

        self.vad.accept_waveform(chunk);
        let is_speech = self.vad.detected();
        // We only need the live speech flag, not the queued speech segments.
        self.vad.clear();

        self.asr_total_duration += kws::CHUNK_DURATION;

        let silence_done = if is_speech {
            self.asr_silence_start = None;
            false
        } else {
            let start = *self.asr_silence_start.get_or_insert_with(Instant::now);
            start.elapsed() >= asr::SILENCE_TIMEOUT
        };
        let timed_out = self.asr_total_duration >= asr::MAX_CAPTURE_DURATION;

        if silence_done || endpoint || timed_out {
            // Flush the stream so trailing frames are decoded before reading the result.
            stream.input_finished();
            while self.asr_recognizer.is_ready(stream) {
                self.asr_recognizer.decode(stream);
            }
            let text = self
                .asr_recognizer
                .get_result(stream)
                .map(|result| result.text.trim().to_string())
                .unwrap_or_default();

            tracing::debug!(silence_done, endpoint, timed_out, "End of command capture");
            if !text.is_empty() {
                self.dispatch(&text);
            }
            self.finish_capture();
        }
    }

    /// Transition: Capturing → Listening.
    fn finish_capture(&mut self) {
        self.asr_stream = None;
        self.asr_silence_start = None;
        self.vad.reset();
        self.kws.reset(&self.kws_stream);
        self.state = PipelineState::Listening;
    }

    /// Hands a recognized command off for execution.
    fn dispatch(&self, text: &str) {
        // TODO: parse `text` and dispatch the command.
        tracing::info!("Command: {text}");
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
        let mut consumer = AudioConsumer::init(rx, 16_000)?;

        consumer.start_capture();
        assert_eq!(consumer.state, PipelineState::Capturing);
        assert!(consumer.asr_stream.is_some());
        assert_eq!(consumer.asr_total_duration, Duration::ZERO);

        // Silence never counts as speech, so capture must end at the latest
        // once MAX_CAPTURE_DURATION worth of audio has been fed.
        let max_chunks = (asr::MAX_CAPTURE_DURATION.as_millis()
            / kws::CHUNK_DURATION.as_millis()) as usize;
        let silence = vec![0.0_f32; kws::CHUNK_SAMPLES];
        for _ in 0..max_chunks {
            if consumer.state == PipelineState::Listening {
                break;
            }
            consumer.process_capturing(&silence);
        }

        assert_eq!(consumer.state, PipelineState::Listening);
        assert!(consumer.asr_stream.is_none());
        Ok(())
    }

    #[test]
    fn audio_consumer_processes_chunks_and_exits_on_disconnect() -> anyhow::Result<()> {
        let (tx, rx) = crossbeam_channel::bounded::<Vec<f32>>(8);
        let mut consumer = AudioConsumer::init(rx, 48_000)?;

        let handle = std::thread::spawn(move || {
            let result = consumer.run();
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
