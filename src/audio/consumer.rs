use std::time::Instant;

use anyhow::Context;
use sherpa_onnx::{KeywordSpotter, KeywordSpotterConfig, OnlineRecognizer, OnlineRecognizerConfig};

use crate::audio::resample::StreamingResampler;
use crate::constants::{asr, audio, kws};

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
    kws_stream: sherpa_onnx::OnlineStream,
    state: PipelineState,

    //asr-related variables
    asr_recognizer: sherpa_onnx::OnlineRecognizer,
    asr_stream: Option<sherpa_onnx::OnlineStream>,
    asr_buffer: Vec<f32>,
    asr_silence_start: Option<Instant>,
    asr_safety_timeout: std::time::Duration,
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

        Ok(Self {
            rx,
            resampler: StreamingResampler::new(sample_rate)?,
            kws,
            input_accum: Vec::new(),
            last_detection: Instant::now(),
            kws_stream,
            state: PipelineState::Listening,
            asr_recognizer,
            asr_stream: None,
            asr_buffer: Vec::new(),
            asr_silence_start: None,
            asr_safety_timeout: asr::SAFETY_TIMEOUT,
        })
    }
    pub fn run(&mut self) -> anyhow::Result<()> {
        loop {
            let chunk = self.rx.recv()?;

            let resampled = self.resampler.process_chunk(&chunk)?;
            self.input_accum.extend_from_slice(&resampled);

            while self.input_accum.len() >= kws::CHUNK_SAMPLES {
                let kws_chunk: Vec<f32> = self.input_accum.drain(..kws::CHUNK_SAMPLES).collect();
                // `chunk` was resampled to 16 kHz above; tell sherpa the rate
                // of the data we are actually handing it, not the device rate.
                self.kws_stream
                    .accept_waveform(audio::TARGET_SAMPLE_RATE as i32, &kws_chunk);
                while self.kws.is_ready(&self.kws_stream) {
                    self.kws.decode(&self.kws_stream);
                }
                //TODO: This print is temporary and remove it after it is proven working
                if let Some(result) = self.kws.get_result(&self.kws_stream) {
                    if !result.keyword.is_empty()
                        && self.last_detection.elapsed() >= kws::COOL_DOWN_DURATION
                    {
                        self.last_detection = Instant::now();
                        tracing::info!("Detected: {}", result.keyword);
                        self.kws.reset(&self.kws_stream);
                    } else if !result.keyword.is_empty() {
                        self.kws.reset(&self.kws_stream);
                    }
                }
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
