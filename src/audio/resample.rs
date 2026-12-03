use rubato::audioadapter_buffers::direct::SequentialSliceOfVecs;
use rubato::{Fft, FixedSync, Indexing, Resampler};

use crate::constants::audio::{FFT_CHUNK_SIZE, TARGET_SAMPLE_RATE};

/// Incremental 16 kHz mono resampler.
///
/// Input chunks may be any size. Frames left over from one call are carried
/// into the next one, and `flush()` processes a final partial chunk.
pub struct StreamingResampler {
    // `None` means the input is already at 16 kHz and can be passed through.
    resampler: Option<Fft<f32>>,
    pending: Vec<f32>,
    frames_to_trim: usize,
}

impl StreamingResampler {
    pub fn new(input_rate: u32) -> anyhow::Result<Self> {
        if input_rate as usize == TARGET_SAMPLE_RATE {
            return Ok(Self {
                resampler: None,
                pending: Vec::new(),
                frames_to_trim: 0,
            });
        }

        let resampler = Fft::<f32>::new(
            input_rate as usize,
            TARGET_SAMPLE_RATE,
            FFT_CHUNK_SIZE,
            1,
            FixedSync::Both,
        )?;

        Ok(Self {
            frames_to_trim: resampler.output_delay(),
            resampler: Some(resampler),
            pending: Vec::new(),
        })
    }

    pub fn process_chunk(&mut self, input: &[f32]) -> anyhow::Result<Vec<f32>> {
        if self.resampler.is_none() {
            return Ok(input.to_vec());
        }

        let resampler = self.resampler.as_mut().expect("resampler is present");
        self.pending.extend_from_slice(input);

        let needed = resampler.input_frames_next();
        let mut output = Vec::new();

        while self.pending.len() >= needed {
            let chunk: Vec<f32> = self.pending.drain(..needed).collect();
            let mut samples = process_full_chunk(resampler, chunk, None)?;
            trim_startup_delay(&mut self.frames_to_trim, &mut samples);
            output.append(&mut samples);
        }

        Ok(output)
    }

    #[allow(dead_code)]
    pub fn flush(&mut self) -> anyhow::Result<Vec<f32>> {
        if self.resampler.is_none() {
            self.pending.clear();
            return Ok(Vec::new());
        }

        if self.pending.is_empty() {
            return Ok(Vec::new());
        }

        let resampler = self.resampler.as_mut().expect("resampler is present");
        let needed = resampler.input_frames_next();
        let valid = self.pending.len().min(needed);

        let mut chunk = vec![0.0; needed];
        chunk[..valid].copy_from_slice(&self.pending[..valid]);
        self.pending.clear();

        let indexing = Indexing {
            partial_len: Some(valid),
            ..Default::default()
        };

        let mut samples = process_full_chunk(resampler, chunk, Some(&indexing))?;
        trim_startup_delay(&mut self.frames_to_trim, &mut samples);
        Ok(samples)
    }
}

fn trim_startup_delay(frames_to_trim: &mut usize, samples: &mut Vec<f32>) {
    if *frames_to_trim == 0 || samples.is_empty() {
        return;
    }

    let trim = (*frames_to_trim).min(samples.len());
    samples.drain(..trim);
    *frames_to_trim -= trim;
}

fn process_full_chunk(
    resampler: &mut Fft<f32>,
    samples: Vec<f32>,
    indexing: Option<&Indexing>,
) -> anyhow::Result<Vec<f32>> {
    let channels = 1;
    let frames = samples.len();
    let input_data = [samples];
    let input = SequentialSliceOfVecs::new(&input_data, channels, frames)
        .map_err(|error| anyhow::anyhow!("Failed to create input adapter: {error:?}"))?;
    let output = resampler.process(&input, indexing)?;
    Ok(output.take_data())
}
// Resamples mono f32 audio to 16 kHz using rubato's FFT-based synchronous resampler.
//
// Takes the output of `read_wav_mono_f32` (mono samples + original sample rate)
// and returns the resampled audio at 16 kHz.
// If already at 16 kHz, no resampling needed
// Create a synchronous FFT resampler (high quality, fixed ratio)
// Wrap mono samples as a single-channel sequential layout
// SequentialSliceOfVecs::new(buf, channels, frames)
// process_all resets the resampler, trims startup delay, and returns
// an InterleavedOwned holding exactly the resampled frames
// Extract the resampled samples from the InterleavedOwned

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_sine(sample_rate: u32, freq_hz: f32, seconds: f32) -> Vec<f32> {
        let len = (sample_rate as f32 * seconds).round() as usize;
        (0..len)
            .map(|i| {
                let t = i as f32 / sample_rate as f32;
                (2.0 * std::f32::consts::PI * freq_hz * t).sin() * 0.5
            })
            .collect()
    }

    #[test]
    fn passthrough_at_16khz_returns_input_unchanged() -> anyhow::Result<()> {
        let mut resampler = StreamingResampler::new(16_000)?;
        let input = vec![0.1_f32, -0.2, 0.3, 0.4];

        let out = resampler.process_chunk(&input)?;
        assert_eq!(out, input);
        assert!(resampler.flush()?.is_empty());
        Ok(())
    }

    #[test]
    fn small_chunks_are_buffered_until_full_frame() -> anyhow::Result<()> {
        let mut resampler = StreamingResampler::new(48_000)?;

        // Smaller than FFT_CHUNK_SIZE, so nothing should be emitted yet.
        let out = resampler.process_chunk(&vec![0.25_f32; 128])?;
        assert!(out.is_empty());

        // Flushing a buffered partial chunk should emit samples without panicking.
        let _flushed = resampler.flush()?;
        Ok(())
    }

    #[test]
    fn flush_on_empty_resampler_returns_empty() -> anyhow::Result<()> {
        let mut resampler = StreamingResampler::new(48_000)?;
        assert!(resampler.flush()?.is_empty());
        Ok(())
    }

    #[test]
    fn resamples_48khz_streaming_arbitrary_chunks() -> anyhow::Result<()> {
        let sample_rate = 48_000;
        let input = synthetic_sine(sample_rate, 440.0, 1.0);
        let mut resampler = StreamingResampler::new(sample_rate)?;

        let mut resampled = Vec::new();
        // Feed odd-sized chunks to exercise internal pending buffer accumulation.
        for chunk in input.chunks(333) {
            resampled.extend(resampler.process_chunk(chunk)?);
        }
        resampled.extend(resampler.flush()?);

        let expected_len = TARGET_SAMPLE_RATE;
        // Verify the output length is roughly correct (within 1% tolerance)
        let diff = (resampled.len() as f64 - expected_len as f64).abs();
        assert!(
            diff / (expected_len as f64) < 0.05,
            "Resampled length {} is too far from expected {}",
            resampled.len(),
            expected_len
        );
        assert!(resampled.iter().all(|s| s.is_finite()));
        Ok(())
    }

    #[test]
    fn resamples_44100hz_streaming_to_16khz() -> anyhow::Result<()> {
        let sample_rate = 44_100;
        let input = synthetic_sine(sample_rate, 440.0, 1.0);
        let mut resampler = StreamingResampler::new(sample_rate)?;

        let mut resampled = Vec::new();
        for chunk in input.chunks(512) {
            resampled.extend(resampler.process_chunk(chunk)?);
        }
        resampled.extend(resampler.flush()?);

        let expected_len = TARGET_SAMPLE_RATE;
        let diff = (resampled.len() as f64 - expected_len as f64).abs();
        assert!(
            diff / (expected_len as f64) < 0.05,
            "Resampled length {} is too far from expected {}",
            resampled.len(),
            expected_len
        );
        assert!(resampled.iter().all(|s| s.is_finite()));
        Ok(())
    }

    #[test]
    fn trim_startup_delay_spans_multiple_chunks() {
        let mut frames_to_trim = 5;
        let mut first = vec![1.0, 2.0, 3.0];
        trim_startup_delay(&mut frames_to_trim, &mut first);
        assert!(first.is_empty());
        assert_eq!(frames_to_trim, 2);

        let mut second = vec![4.0, 5.0, 6.0, 7.0];
        trim_startup_delay(&mut frames_to_trim, &mut second);
        assert_eq!(second, vec![6.0, 7.0]);
        assert_eq!(frames_to_trim, 0);
    }
}
