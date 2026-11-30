use rubato::{Fft, FixedSync, Resampler};
use rubato::audioadapter_buffers::direct::SequentialSliceOfVecs;

const TARGET_SAMPLE_RATE: usize = 16_000;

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
