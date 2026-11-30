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

    #[test]
    fn read_test_wav_file() -> anyhow::Result<()> {
        const PATH: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/test.wav");
        let test = read_wav_mono_f32(PATH)?;
        println!("{:?}", test.1);
        Ok(())
    }
    #[test]
    fn write_test_wav_file() -> anyhow::Result<()> {
        const PATH: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/test.wav");
        const OUT_PATH: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/test_mono_nil.wav");
        write_wav_mono(PATH,OUT_PATH)?;
        Ok(())
    }
}