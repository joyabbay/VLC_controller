//TODO: Will change this function to fit in pipeline eventually
//This function normalizes the samples which audio recorder gives to mono
pub fn read_wav_mono_f32(file_path: &str) -> anyhow::Result<(Vec<f32>,u32)>{
    let mut reader = hound::WavReader::open(file_path)?;
    let spec = reader.spec();
    let sample_rate = spec.sample_rate;
    let channels = spec.channels as usize;

    // Hound requires the requested sample type to match the WAV's stored
    // format, so convert each supported format into normalized f32 samples.
    let samples: Vec<f32> = match (spec.sample_format, spec.bits_per_sample) {
        (hound::SampleFormat::Float, 32) => reader
            .samples::<f32>()
            .collect::<std::result::Result<Vec<_>, _>>()?,
        (hound::SampleFormat::Int, 8) => reader
            .samples::<i8>()
            .map(|sample| sample.map(|sample| sample as f32 / 128.0))
            .collect::<std::result::Result<Vec<_>, _>>()?,
        (hound::SampleFormat::Int, 16) => reader
            .samples::<i16>()
            .map(|sample| sample.map(|sample| sample as f32 / 32_768.0))
            .collect::<std::result::Result<Vec<_>, _>>()?,
        (hound::SampleFormat::Int, 24) => reader
            .samples::<i32>()
            .map(|sample| sample.map(|sample| sample as f32 / 8_388_608.0))
            .collect::<std::result::Result<Vec<_>, _>>()?,
        (hound::SampleFormat::Int, 32) => reader
            .samples::<i32>()
            .map(|sample| sample.map(|sample| sample as f32 / 2_147_483_648.0))
            .collect::<std::result::Result<Vec<_>, _>>()?,
        format => anyhow::bail!("Unsupported WAV sample format: {format:?}"),
    };
    let mono: Vec<f32> = if channels != 1 {
        samples.chunks(channels).map(|chunk| {
            chunk.iter().sum::<f32>() / chunk.len() as f32
        }).collect()
    } else{
        samples
    };
    Ok((mono,sample_rate))
}

/// Reads `input_path`, downmixes it to mono, and writes it to `output_path`
/// as a 32-bit float WAV file.
pub fn write_wav_mono(input_path: &str, output_path: &str) -> anyhow::Result<()> {
    let (mono, sample_rate) = read_wav_mono_f32(input_path)?;

    let spec = hound::WavSpec {
        channels: 1,
        sample_rate,
        bits_per_sample: 32,
        sample_format: hound::SampleFormat::Float,
    };

    let mut writer = hound::WavWriter::create(output_path, spec)?;
    for sample in mono {
        writer.write_sample(sample)?;
    }
    writer.finalize()?;

    Ok(())
}



#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn temp_wav_path(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!(
            "vlc_controller_{}_{}.wav",
            std::process::id(),
            name
        ))
    }

    #[test]
    fn read_wav_mono_f32_downmixes_stereo_i16() -> anyhow::Result<()> {
        let path = temp_wav_path("stereo_i16");
        let spec = hound::WavSpec {
            channels: 2,
            sample_rate: 16_000,
            bits_per_sample: 16,
            sample_format: hound::SampleFormat::Int,
        };
        {
            let mut writer = hound::WavWriter::create(&path, spec)?;
            writer.write_sample(16_384_i16)?; // 0.5
            writer.write_sample(-16_384_i16)?; // -0.5 -> avg 0.0
            writer.write_sample(16_384_i16)?; // 0.5
            writer.write_sample(16_384_i16)?; // 0.5  -> avg 0.5
            writer.finalize()?;
        }

        let (mono, sr) = read_wav_mono_f32(path.to_str().unwrap())?;
        let _ = std::fs::remove_file(&path);

        assert_eq!(sr, 16_000);
        assert_eq!(mono.len(), 2);
        assert!(mono[0].abs() < 1e-4);
        assert!((mono[1] - 0.5).abs() < 1e-4);
        Ok(())
    }

    #[test]
    fn write_wav_mono_outputs_mono_float_wav() -> anyhow::Result<()> {
        let in_path = temp_wav_path("in_stereo_f32");
        let out_path = temp_wav_path("out_mono_f32");
        let spec = hound::WavSpec {
            channels: 2,
            sample_rate: 48_000,
            bits_per_sample: 32,
            sample_format: hound::SampleFormat::Float,
        };
        {
            let mut writer = hound::WavWriter::create(&in_path, spec)?;
            for sample in [0.2_f32, 0.6, -0.4, 0.4] {
                writer.write_sample(sample)?;
            }
            writer.finalize()?;
        }

        write_wav_mono(in_path.to_str().unwrap(), out_path.to_str().unwrap())?;
        let (mono, sr) = read_wav_mono_f32(out_path.to_str().unwrap())?;

        let _ = std::fs::remove_file(&in_path);
        let _ = std::fs::remove_file(&out_path);

        assert_eq!(sr, 48_000);
        assert_eq!(mono.len(), 2);
        assert!((mono[0] - 0.4).abs() < 1e-6);
        assert!(mono[1].abs() < 1e-6);
        Ok(())
    }
}