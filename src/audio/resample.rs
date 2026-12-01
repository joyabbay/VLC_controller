use rubato::audioadapter_buffers::direct::SequentialSliceOfVecs;
use rubato::{Fft, FixedSync, Indexing, Resampler};

pub const TARGET_SAMPLE_RATE: usize = 16_000;
const FFT_CHUNK_SIZE: usize = 1024;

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
            let mut samples = process_full_chunk(resampler, &chunk, None)?;
            trim_startup_delay(&mut self.frames_to_trim, &mut samples);
            output.append(&mut samples);
        }

        Ok(output)
    }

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

        let mut samples = process_full_chunk(resampler, &chunk, Some(&indexing))?;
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
    samples: &[f32],
    indexing: Option<&Indexing>,
) -> anyhow::Result<Vec<f32>> {
    let channels = 1;
    let input_data = vec![samples.to_vec()];
    let input = SequentialSliceOfVecs::new(&input_data, channels, samples.len())
        .map_err(|error| anyhow::anyhow!("Failed to create input adapter: {error:?}"))?;
    let output = resampler.process(&input, indexing)?;
    Ok(output.take_data())
}
#[cfg(test)]
/// Resamples mono f32 audio to 16 kHz using rubato's FFT-based synchronous resampler.
///
/// Takes the output of `read_wav_mono_f32` (mono samples + original sample rate)
/// and returns the resampled audio at 16 kHz.
pub fn resample_to_16khz(mono_samples: &[f32], original_sample_rate: u32) -> anyhow::Result<Vec<f32>> {
    let sr_in = original_sample_rate as usize;

    // If already at 16 kHz, no resampling needed
    if sr_in == TARGET_SAMPLE_RATE {
        return Ok(mono_samples.to_vec());
    }

    let channels = 1;
    let chunk_size = 1024;
    let num_frames = mono_samples.len();

    // Create a synchronous FFT resampler (high quality, fixed ratio)
    let mut resampler = Fft::<f32>::new(
        sr_in,
        TARGET_SAMPLE_RATE,
        chunk_size,
        channels,
        FixedSync::Both,
    )?;

    // Wrap mono samples as a single-channel sequential layout
    // SequentialSliceOfVecs::new(buf, channels, frames)
    let input_data = vec![mono_samples.to_vec()];
    let input_adapter = SequentialSliceOfVecs::new(&input_data, channels, num_frames)
        .map_err(|e| anyhow::anyhow!("Failed to create input adapter: {:?}", e))?;

    // process_all resets the resampler, trims startup delay, and returns
    // an InterleavedOwned holding exactly the resampled frames
    let output = resampler.process_all(&input_adapter, num_frames, None)?;
    // Extract the resampled samples from the InterleavedOwned
    Ok(output.take_data())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::format::read_wav_mono_f32;

    #[test]
    fn resample_test_wav_to_16khz() -> anyhow::Result<()> {
        const PATH: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/test.wav");
        let (mono, sample_rate) = read_wav_mono_f32(PATH)?;
        println!("Original: {} samples at {} Hz", mono.len(), sample_rate);

        let resampled = resample_to_16khz(&mono, sample_rate)?;
        let expected_len = (mono.len() as f64 * 16000.0 / sample_rate as f64).round() as usize;
        println!(
            "Resampled: {} samples at 16000 Hz (expected ~{})",
            resampled.len(),
            expected_len
        );

        // Verify the output length is roughly correct (within 1% tolerance)
        let diff = (resampled.len() as f64 - expected_len as f64).abs();
        assert!(
            diff / (expected_len as f64) < 0.01,
            "Resampled length {} is too far from expected {}",
            resampled.len(),
            expected_len
        );

        Ok(())
    }
}
