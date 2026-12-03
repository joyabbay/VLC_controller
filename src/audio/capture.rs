use anyhow::Context;
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{FromSample, I24, SampleFormat, SizedSample, StreamConfig, SupportedStreamConfig, U24};

use crate::constants::audio::TARGET_SAMPLE_RATE;

//todo: handle overflows elegantly instead of just stopping

//TODO: Later on refactor all anyhows to thiserror
#[cfg(test)]
fn enumerate_devices() -> anyhow::Result<()> {
    //we will concern ourselves only with input devices
    let available_devices = cpal::available_hosts();
    for host_id in available_devices {
        let host = cpal::host_from_id(host_id)?;
        let device_in = host.default_input_device();
        match device_in {
            Some(device) => {
                let config = device.default_input_config()?;
                println!("Default input config {:?}", config);
            }
            None => {
                println!("No default input device found for host");
            }
        }
    }
    Ok(())
}

pub struct Recorder {
    //Arc: allows multiple threads to own same date
    //Mutex: allows only one thread  to mutate value in the variable
    //Arc<Mutex<>>: allows multiple threads to safely own and mutate same data
    //i.e, shared ownership + thread safe mutable access
    //TODO: Check what is lock poisoning
    //NOTE: tokio recommends using std::sync::Mutex when lock is held for brief amount of period
    // and never held across .await
    //difference between std::sync::Mutex and tokio one doesnt block the OS thread
    //Now we will use crossbeam-channel to write our output from capture
    buffer: crossbeam_channel::Sender<Vec<f32>>,

    // The stream stops when it is dropped, so keep it alive for as long as the
    // recorder exists.
    stream: Option<cpal::Stream>,
    //channels are usually small numbers

    //This is meant to be used only while testing
    channels: u16,
    sample_rate: u32,
    sample_format: SampleFormat,
}

fn sample_to_f32<T>(sample: T) -> f32
where
    T: SizedSample,
    f32: FromSample<T>,
{
    <f32 as FromSample<T>>::from_sample_(sample)
}

// Tests keep the original interleaved layout so the recorded WAV can use the
// device's real channel count.
// A poisoned lock means another callback panicked. Don't panic here too:
// audio callbacks should be as non-disruptive as possible.

// The voice pipeline consumes mono audio. Average each interleaved frame into
// one f32 sample and hand the completed chunk to the next stage.
fn append_samples<T>(data: &[T], sender: &crossbeam_channel::Sender<Vec<f32>>, channels: usize)
where
    T: SizedSample,
    f32: FromSample<T>,
{
    if channels == 0 {
        return;
    }

    let mono: Vec<f32> = if channels == 1 {
        data.iter().copied().map(sample_to_f32::<T>).collect()
    } else {
        let inv_channels = 1.0 / channels as f32;
        data.chunks_exact(channels)
            .map(|frame| frame.iter().copied().map(sample_to_f32::<T>).sum::<f32>() * inv_channels)
            .collect()
    };

    // Don't block the real-time audio callback if the consumer is behind.
    if sender.try_send(mono).is_err() {
        tracing::warn!("Audio capture channel is full; dropping chunk");
    }
}

fn select_input_config(device: &cpal::Device) -> anyhow::Result<SupportedStreamConfig> {
    let target_rate = TARGET_SAMPLE_RATE as u32;
    if let Ok(configs) = device.supported_input_configs() {
        let preferred = configs
            .filter(|range| range.contains_rate(target_rate))
            .max_by_key(|range| {
                (
                    range.channels() == 1,
                    range.sample_format() == SampleFormat::F32,
                    range.sample_format() == SampleFormat::I16,
                )
            })
            .map(|range| range.with_sample_rate(target_rate));

        if let Some(config) = preferred {
            return Ok(config);
        }
    }

    device
        .default_input_config()
        .context("No default input config found")
}

fn log_stream_error(error: cpal::Error) {
    tracing::error!("Audio capture stream error: {error}");
}

impl Recorder {
    ///Initialize the recorder for default host
    /// We need to send the channel to initialize
    pub fn new(channel: crossbeam_channel::Sender<Vec<f32>>) -> anyhow::Result<Self> {
        Ok(Self {
            buffer: channel,
            stream: None,
            channels: 2,
            sample_format: SampleFormat::F32,
            //Todo: #1 use devices sample rate
            sample_rate: 44100,
        })
    }

    pub fn start(&mut self) -> anyhow::Result<()> {
        if self.stream.is_some() {
            anyhow::bail!("Audio capture has already been started");
        }

        let host = cpal::default_host();
        let device = host.default_input_device();
        let input_device = if let Some(input_device) = device {
            input_device
        } else {
            anyhow::bail!("No default input device found for host");
        };
        let input_config = select_input_config(&input_device)?;

        self.sample_rate = input_config.sample_rate();
        self.channels = input_config.channels();
        let sample_format = input_config.sample_format();
        self.sample_format = sample_format;
        let channels_usize = self.channels as usize;

        let stream_config: StreamConfig = input_config.into();
        tracing::info!(
            "Starting audio capture: {:?} Hz and {:?} channels",
            self.sample_rate,
            self.channels
        );

        //macro: here ty means type
        macro_rules! build_stream {
            ($sample_type:ty) => {{
                let buffer = self.buffer.clone();
                input_device
                    .build_input_stream::<$sample_type, _, _>(
                        stream_config.clone(),
                        move |data: &[$sample_type], _| {
                            append_samples(data, &buffer, channels_usize)
                        },
                        log_stream_error,
                        None,
                    )
                    .with_context(|| {
                        format!("Failed to build input stream for {sample_format:?}")
                    })?
            }};
        }

        let stream = match sample_format {
            SampleFormat::I8 => build_stream!(i8),
            SampleFormat::I16 => build_stream!(i16),
            SampleFormat::I24 => build_stream!(I24),
            SampleFormat::I32 => build_stream!(i32),
            SampleFormat::I64 => build_stream!(i64),
            SampleFormat::U8 => build_stream!(u8),
            SampleFormat::U16 => build_stream!(u16),
            SampleFormat::U24 => build_stream!(U24),
            SampleFormat::U32 => build_stream!(u32),
            SampleFormat::U64 => build_stream!(u64),
            SampleFormat::F32 => build_stream!(f32),
            SampleFormat::F64 => build_stream!(f64),
            format => anyhow::bail!("Unsupported input sample format: {format:?}"),
        };

        stream
            .play()
            .context("Failed to start audio capture stream")?;
        self.stream = Some(stream);

        // Tests use a bounded recording so they can inspect the captured
        // samples without having to stop the stream explicitly.
        //when stream is dropped recording stops by itself

        Ok(())
    }
    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // The test buffer stores normalized f32 samples, including all
    // interleaved channels, so write them as a 32-bit float WAV.

    #[test]
    fn print_devices() {
        enumerate_devices().unwrap();
    }

    #[test]
    fn append_samples_downmixes_stereo_to_mono() {
        let (tx, rx) = crossbeam_channel::bounded(4);
        let stereo = [1.0_f32, -1.0, 0.5, 0.5, 0.0, 1.0];

        append_samples(&stereo, &tx, 2);

        let mono = rx.try_recv().expect("expected mono chunk");
        assert_eq!(mono.len(), 3);
        assert!((mono[0] - 0.0).abs() < 1e-6);
        assert!((mono[1] - 0.5).abs() < 1e-6);
        assert!((mono[2] - 0.5).abs() < 1e-6);
    }

    #[test]
    fn append_samples_downmixes_i16_stereo() {
        let (tx, rx) = crossbeam_channel::bounded(4);
        let stereo = [i16::MAX, i16::MIN, 0_i16, 0_i16];

        append_samples(&stereo, &tx, 2);

        let mono = rx.try_recv().expect("expected mono chunk");
        assert_eq!(mono.len(), 2);
        assert!(mono[0].abs() < 1e-4);
        assert_eq!(mono[1], 0.0);
    }

    #[test]
    fn append_samples_passes_through_mono() {
        let (tx, rx) = crossbeam_channel::bounded(4);
        let input = [0.1_f32, -0.2, 0.3];

        append_samples(&input, &tx, 1);

        let mono = rx.try_recv().expect("expected mono chunk");
        assert_eq!(mono, input);
    }

    #[test]
    fn append_samples_ignores_zero_channels() {
        let (tx, rx) = crossbeam_channel::bounded(4);
        append_samples(&[0.5_f32, 0.5], &tx, 0);
        assert!(rx.try_recv().is_err());
    }

    #[test]
    fn append_samples_ignores_incomplete_trailing_frame() {
        let (tx, rx) = crossbeam_channel::bounded(4);
        let stereo_with_extra = [0.2_f32, 0.4, 0.8];

        append_samples(&stereo_with_extra, &tx, 2);

        let mono = rx.try_recv().expect("expected mono chunk");
        assert_eq!(mono.len(), 1);
        assert!((mono[0] - 0.3).abs() < 1e-6);
    }

    #[test]
    fn append_samples_drops_chunk_when_channel_is_full() {
        let (tx, rx) = crossbeam_channel::bounded(1);

        append_samples(&[0.25_f32], &tx, 1);
        // Second send must not block or panic when the bounded channel is full.
        append_samples(&[0.75_f32], &tx, 1);

        assert_eq!(rx.try_recv().unwrap(), vec![0.25_f32]);
        assert!(rx.try_recv().is_err());
    }

    #[test]
    fn recorder_new_sets_default_config() -> anyhow::Result<()> {
        let (tx, _rx) = crossbeam_channel::bounded(4);
        let recorder = Recorder::new(tx)?;
        assert_eq!(recorder.sample_rate(), 44100);
        assert_eq!(recorder.channels, 2);
        assert!(recorder.stream.is_none());
        Ok(())
    }
}
/*
Fields of device input config explained:
Channels:
how many signals come at once in one frame
2= stereo(LRLRLR) L+R interleaved
1= mono
There can be more than 2 channels as well

Sample rate:
how many samples arrive per second per channel

Sample format:
How each sample is stored as number i16 or f32 etc...

A sample can be though as a single measurement of microphones signal at a particular instant in time
So sample rate of 48000Hz mean our microphone measures samples at that frequency
So sample is amplitude of sound in adjusted units at that instant of time
*/
