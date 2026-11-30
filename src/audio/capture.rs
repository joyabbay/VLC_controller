use std::sync::{Arc, Mutex};

use anyhow::Context;
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{FromSample, I24, SampleFormat, SizedSample, StreamConfig, U24};



//todo: handle overflows elegantly instead of just stopping
const MAX_BUFFER_SIZE: usize = 48000*60*10;
//TODO: Later on refactor all anyhows to thiserror
#[cfg(test)]
fn enumerate_devices() -> anyhow::Result<()>{
    //we will concern ourselves only with input devices
    let available_devices = cpal::available_hosts();
    for host_id in available_devices {
        let host = cpal::host_from_id(host_id)?;
        let device_in = host.default_input_device();
        match device_in{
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
pub struct Recorder{
    //Arc: allows multiple threads to own same date
    //Mutex: allows only one thread  to mutate value in the variable
    //Arc<Mutex<>>: allows multiple threads to safely own and mutate same data
    //i.e, shared ownership + thread safe mutable access
    //TODO: Check what is lock poisoning
    //NOTE: tokio recommends using std::sync::Mutex when lock is held for brief amount of period
    // and never held across .await
    //difference between std::sync::Mutex and tokio::sync::Mutex is tokio one doesnt block the OS thread
    buffer: Arc<Mutex<Vec<f32>>>,
    // The stream stops when it is dropped, so keep it alive for as long as the
    // recorder exists.
    stream: Option<cpal::Stream>,
    //channels are usually small numbers
    //This is meant to be used only while testing
    #[cfg(test)]
    duration: Option<std::time::Duration>,
    channels: u16,
    sample_rate: u32,
    sample_format: SampleFormat,

}

fn append_samples<T>(data: &[T], buffer: &Arc<Mutex<Vec<f32>>>)
where
    T: SizedSample,
    f32: FromSample<T>,
{
    // A poisoned lock means another callback panicked. Don't panic here too:
    // audio callbacks should be as non-disruptive as possible.CHeck again
    if let Ok(mut samples) = buffer.lock() {

        samples.extend(
            //we are mapping the data to [f32] and doing extend from slice
            data.iter()
                .copied()
                .map(|sample| f32::from_sample_(sample)),
        );
    }
}

fn log_stream_error(error: cpal::Error) {
    eprintln!("Audio capture stream error: {error}");
}

impl Recorder {
    ///Initialize the recorder for default host
    pub fn new() -> anyhow::Result<Self>{
        Ok(
            Self{
                buffer: Arc::new(Mutex::new(Vec::new())),
                stream: None,
                channels: 2,
                sample_format: SampleFormat::F32,
                sample_rate: 44100,
                #[cfg(test)]
                duration: Some(std::time::Duration::from_secs(5)),
            }
        )
    }

    #[cfg(test)]
    fn init_with_duration(duration: Option<std::time::Duration>) -> anyhow::Result<Self>{
        Ok(
            Self{
                buffer: Arc::new(Mutex::new(Vec::new())),
                stream: None,
                channels: 2,
                sample_format: SampleFormat::F32,
                sample_rate: 44100,
                #[cfg(test)]
                duration
            }
        )
    }
    pub fn start(&mut self) -> anyhow::Result<()>{
        if self.stream.is_some() {
            anyhow::bail!("Audio capture has already been started");
        }

        let host = cpal::default_host();
        let device = host.default_input_device();
        let input_device = if let Some(input_device) = device {
            input_device
        } else{
            anyhow::bail!("No default input device found for host");
        };
        let input_config = input_device
            .default_input_config()
            .context("No default input config found")?;

        self.sample_rate = input_config.sample_rate();
        self.channels = input_config.channels();
        let sample_format = input_config.sample_format();
        self.sample_format = sample_format;

        let stream_config: StreamConfig = input_config.into();
        println!("Starting audio capture: {:?} Hz and {:?} channels",self.sample_rate, self.channels);

        //macro: here ty means type
        macro_rules! build_stream {
            ($sample_type:ty) => {{
                let buffer = Arc::clone(&self.buffer);
                input_device
                    .build_input_stream::<$sample_type, _, _>(
                        stream_config.clone(),
                        move |data: &[$sample_type], _| append_samples(data, &buffer),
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

        stream.play().context("Failed to start audio capture stream")?;
        self.stream = Some(stream);

        // Tests use a bounded recording so they can inspect the captured
        // samples without having to stop the stream explicitly.
        #[cfg(test)]
        if let Some(duration) = self.duration.take() {
            std::thread::sleep(duration);
            //when stream is dropped recording stops by itself
            self.stream = None;
        }

        Ok(())
    }
}


#[cfg(test)]
mod tests {
    use super::*;
#[test]
fn print_devices() {
    enumerate_devices().unwrap();
}
    #[test]
    fn record_wav() -> anyhow::Result<()>{
        use hound::{SampleFormat, WavSpec, WavWriter};

        const PATH: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/test_nil.wav");
        let mut recorder = Recorder::init_with_duration(Some(std::time::Duration::from_secs(20)))?;
        recorder.start()?;
        let wav_spec = WavSpec{
            channels: recorder.channels,
            sample_rate: recorder.sample_rate,
            sample_format: if recorder.sample_format.is_float(){SampleFormat
            ::Float} else{SampleFormat::Int},
            bits_per_sample: recorder.sample_format.bits_per_sample() as u16,
        };

        let mut writer = WavWriter::create(PATH, wav_spec)?;

        for &sample in recorder.buffer.lock().unwrap().iter() {
            writer.write_sample(sample)?;
        }

        writer.finalize()?;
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