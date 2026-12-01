#[cfg(not(test))]
use crate::audio::{capture::Recorder, consumer::AudioConsumer};

// `Recorder::new` only exists outside `cfg(test)` (test builds capture into an
// in-memory buffer), so the production pipeline is unavailable to unit tests.
#[cfg(not(test))]
pub fn run() -> anyhow::Result<()> {
    let (tx, rx) = crossbeam_channel::bounded::<Vec<f32>>(10);
    let mut recorder = Recorder::new(tx)?;
    recorder.start()?;
    let input_rate = recorder.sample_rate();
    let mut consumer = AudioConsumer::init(rx, input_rate)?;
    let consumer_handle = std::thread::spawn(move || {
        let _ = consumer.run();
    });
    consumer_handle
        .join()
        .map_err(|_| anyhow::anyhow!("consumer thread panicked"))?;
    Ok(())
}
