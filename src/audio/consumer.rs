use std::time::Instant;

use anyhow::Context;
use sherpa_onnx::{KeywordSpotter, KeywordSpotterConfig};

use crate::audio::resample::{StreamingResampler, TARGET_SAMPLE_RATE};
const MODEL_DIR: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/models/sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01"
);
const INPUT_ACCUM_LEN: usize = 1600;
const COOL_DOWN_DURATION: std::time::Duration = std::time::Duration::from_millis(1000);
pub struct AudioConsumer {
    rx: crossbeam_channel::Receiver<Vec<f32>>,
    resampler: StreamingResampler,
    kws: KeywordSpotter,
    input_accum: Vec<f32>,
    output_accum: Vec<f32>,
    last_detection: Instant,
    stream: sherpa_onnx::OnlineStream,
}

impl AudioConsumer {
    pub fn init(
        rx: crossbeam_channel::Receiver<Vec<f32>>,
        sample_rate: u32,
    ) -> anyhow::Result<Self> {
        let mut config = KeywordSpotterConfig::default();

        config.model_config.transducer.encoder = Some(format!(
            "{MODEL_DIR}/encoder-epoch-12-avg-2-chunk-16-left-64.onnx"
        ));
        config.model_config.transducer.decoder = Some(format!(
            "{MODEL_DIR}/decoder-epoch-12-avg-2-chunk-16-left-64.onnx"
        ));
        config.model_config.transducer.joiner = Some(format!(
            "{MODEL_DIR}/joiner-epoch-12-avg-2-chunk-16-left-64.onnx"
        ));
        config.model_config.tokens = Some(format!("{MODEL_DIR}/tokens.txt"));
        config.model_config.provider = Some("cpu".to_string());
        config.model_config.num_threads = 1;
        config.keywords_file = Some(format!("{MODEL_DIR}/keywords.txt"));

        let kws = KeywordSpotter::create(&config).context("Failed to create keyword spotter")?;
        let stream = kws.create_stream();

        Ok(Self {
            rx,
            resampler: StreamingResampler::new(sample_rate)?,
            kws,
            input_accum: Vec::new(),
            output_accum: Vec::new(),
            last_detection: Instant::now(),
            stream,
        })
    }
    pub fn run(&mut self) -> anyhow::Result<()> {
        loop {
            let chunk = self.rx.recv()?;

            let resampled = self.resampler.process_chunk(&chunk)?;
            self.input_accum.extend_from_slice(&resampled);

            while self.input_accum.len() > INPUT_ACCUM_LEN {
                let kws_chunk: Vec<f32> = self.input_accum.drain(..INPUT_ACCUM_LEN).collect();
                // `chunk` was resampled to 16 kHz above; tell sherpa the rate
                // of the data we are actually handing it, not the device rate.
                self.stream
                    .accept_waveform(TARGET_SAMPLE_RATE as i32, &kws_chunk);
                while self.kws.is_ready(&self.stream) {
                    self.kws.decode(&self.stream);
                }
                //TODO: This print is temporary and remove it after it is proven working
                if let Some(result) = self.kws.get_result(&self.stream) {
                    if !result.keyword.is_empty()
                        && self.last_detection.elapsed() >= COOL_DOWN_DURATION
                    {
                        self.last_detection = Instant::now();
                        tracing::info!("Detected: {}", result.keyword);
                        self.kws.reset(&self.stream);
                    } else if !result.keyword.is_empty() {
                        self.kws.reset(&self.stream);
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
            remaining <= INPUT_ACCUM_LEN,
            "expected remaining buffered samples ({remaining}) <= {INPUT_ACCUM_LEN}"
        );
        Ok(())
    }
}
