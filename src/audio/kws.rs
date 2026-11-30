#[cfg(test)]
use std::path::Path;

#[cfg(test)]
use anyhow::Context;
#[cfg(test)]
use sherpa_onnx::{KeywordSpotter, KeywordSpotterConfig, OnlineStream};

#[cfg(test)]
const SAMPLE_RATE: u32 = 16_000;
#[cfg(test)]
const CHUNK_MS: usize = 100;
#[cfg(test)]
const CHUNK_SAMPLES: usize = (SAMPLE_RATE as usize * CHUNK_MS) / 1000;

#[cfg(test)]
const MODEL_DIR: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/models/sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01"
);
#[cfg(test)]
const TEST_WAV_16K: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/test_16k.wav");
#[cfg(test)]
const TEST_WAV_FALLBACK: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/alexa_test_audio/3_keyword_multiple.wav"
);

#[cfg(test)]
fn test_wav_samples() -> anyhow::Result<Vec<f32>> {
    let path = if Path::new(TEST_WAV_16K).exists() {
        TEST_WAV_16K
    } else {
        TEST_WAV_FALLBACK
    };
    println!("Loading WAV samples from {}", path);

    let (samples, sample_rate) = crate::audio::format::read_wav_mono_f32(path)
        .with_context(|| format!("failed to read WAV file {path}"))?;

    if sample_rate == SAMPLE_RATE {
        Ok(samples)
    } else {
        crate::audio::resample::resample_to_16khz(&samples, sample_rate)
            .with_context(|| format!("failed to resample {path} from {sample_rate} Hz"))
    }
}

#[cfg(test)]
fn test_keyword_spotter_config() -> KeywordSpotterConfig {
    let mut config = KeywordSpotterConfig::default();
    //Our model files,use only kws model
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

    config
}

#[cfg(test)]
fn print_result(kws: &KeywordSpotter, stream: &OnlineStream) {
    if let Some(result) = kws.get_result(stream) {
        if result.keyword.is_empty() {
            return;
        }

        let detected_at = result
            .timestamps
            .last()
            .copied()
            .unwrap_or(result.start_time);

        println!(
            "Detected '{}' at {:.2}s (token timestamps: {:?})",
            result.keyword, detected_at, result.timestamps
        );
        kws.reset(stream);
    }
}

#[cfg(test)]
fn detect_keywords(samples: &[f32]) -> anyhow::Result<()> {
    let config = test_keyword_spotter_config();
    let kws = KeywordSpotter::create(&config).context("failed to create KeywordSpotter")?;
    let stream = kws.create_stream();

    for chunk in samples.chunks(CHUNK_SAMPLES) {
        stream.accept_waveform(SAMPLE_RATE as i32, chunk);

        // Only decode when the feature extractor has enough audio. Decoding
        // unconditionally can ask for frames that are not available yet.
        while kws.is_ready(&stream) {
            kws.decode(&stream);
            print_result(&kws, &stream);
        }
    }
    //The last detection in the above loop may not be finished so down we are flushing it manually
    let tail_padding = vec![0.0; SAMPLE_RATE as usize / 2];
    stream.accept_waveform(SAMPLE_RATE as i32, &tail_padding);
    stream.input_finished();
    while kws.is_ready(&stream) {
        kws.decode(&stream);
        print_result(&kws, &stream);
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detect_keywords_in_wav_file() -> anyhow::Result<()> {
        let samples = test_wav_samples()?;
        println!(
            "Loaded {} samples at {} Hz; feeding {} ms chunks",
            samples.len(),
            SAMPLE_RATE,
            CHUNK_MS
        );

        detect_keywords(&samples)
    }
}
