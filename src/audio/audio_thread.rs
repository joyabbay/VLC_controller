use tokio::sync::mpsc;

use crate::{
    audio::{capture::Recorder, consumer::AudioConsumer},
    command::VlcCommand,
    constants::audio,
};

pub struct AudioHandle {
    pub recorder: Recorder,
    pub consumer_handle: std::thread::JoinHandle<()>,
}
// `Recorder::new` only exists outside `cfg(test)` (test builds capture into an
// in-memory buffer), so the production pipeline is unavailable to unit tests.
pub fn run(cmd_tx: &mpsc::Sender<VlcCommand>) -> anyhow::Result<AudioHandle> {
    let (audio_tx, audio_rx) =
        crossbeam_channel::bounded::<Vec<f32>>(audio::CAPTURE_CHANNEL_CAPACITY);
    let mut recorder = Recorder::new(audio_tx)?;
    recorder.start()?;
    let input_rate = recorder.sample_rate();
    let mut consumer = AudioConsumer::init(audio_rx, input_rate)?;
    let drained = consumer.drain_pending();
    if drained > 0 {
        tracing::debug!(drained, "Drained stale startup audio chunks");
    }
    let cmd_tx = cmd_tx.clone();
    let consumer_handle = std::thread::spawn(move || {
        let _ = consumer.run(cmd_tx);
    });
    Ok(AudioHandle {
        recorder,
        consumer_handle,
    })
}
