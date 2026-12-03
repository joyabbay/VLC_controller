//! Temporary end-to-end smoke test for the live audio pipeline built in
//! `src/audio/audio_thread.rs`:
//!
//! ```text
//! microphone -> Recorder -> crossbeam channel -> AudioConsumer
//!                                                   (resample -> KWS)
//! ```
//!
//! Two cases are covered:
//!
//! * [`wav_pipeline_reaches_consumer`] feeds a WAV fixture through the real
//!   capture/consumer wiring, so no microphone is needed. It exercises the
//!   resampler and the keyword spotter.
//! * [`live_pipeline_prints_detections`] opens the default microphone and
//!   relays ~15 seconds of live audio through the same pipeline.
//!
//! Run them with:
//!
//! ```bash
//! cargo test --test audio_pipe_test -- --nocapture
//! cargo test --test audio_pipe_test -- --ignored --nocapture
//! ```
//!
//! `AudioConsumer` prints `Detected: <keyword>` when a wake word fires, so
//! watch stdout for those lines. This file is scratch scaffolding and can be
//! deleted once the pipeline is verified.

use std::time::{Duration, Instant};

use anyhow::Context;
use vlc_controller::audio::{capture::Recorder, consumer::AudioConsumer};

// 24 kHz mono fixture. Not 16 kHz on purpose: it forces the streaming
// resampler to run before the keyword spotter sees the audio.

/// Feeds a WAV file through the same channel/consumer wiring used by
/// `audio_thread::run()`. Deterministic, so this runs as a normal test.
#[test]
fn synthetic_pipeline_reaches_consumer() -> anyhow::Result<()> {
    let sample_rate: u32 = 48_000;
    // Generate 1.5 seconds of synthetic 48 kHz mono audio so the streaming
    // resampler and keyword spotter both run without relying on static WAV files.
    let total_samples = (sample_rate as usize * 3) / 2;
    let samples: Vec<f32> = (0..total_samples)
        .map(|i| {
            let t = i as f32 / sample_rate as f32;
            (2.0 * std::f32::consts::PI * 440.0 * t).sin() * 0.25
        })
        .collect();
    println!(
        "Feeding {} synthetic samples at {} Hz through the consumer",
        samples.len(),
        sample_rate
    );

    let (tx, rx) = crossbeam_channel::bounded::<Vec<f32>>(10);
    let (cmd_tx, _cmd_rx) = tokio::sync::mpsc::channel(8);
    let mut consumer = AudioConsumer::init(rx, sample_rate).context("failed to init consumer")?;
    let consumer_thread = std::thread::spawn(move || {
        // The loop only exits when the channel closes; the error is expected.
        let _ = consumer.run(cmd_tx);
    });

    // `AudioConsumer` uses a wall-clock cooldown before it reports a keyword.
    // Feeding the file takes far less than that, so wait it out first;
    // otherwise every detection would be suppressed.

    // ~100 ms chunks, matching what the KWS stage wants. `send` blocks when the
    // bounded channel is full, so the feeder stays in lockstep with the
    // consumer instead of racing ahead.
    let chunk_len = (sample_rate as usize / 10).max(1);
    let mut chunks = 0usize;
    for chunk in samples.chunks(chunk_len) {
        tx.send(chunk.to_vec())
            .context("consumer hung up while feeding chunks")?;
        chunks += 1;
    }
    // Dropping the last sender makes `AudioConsumer::run`'s `recv()` return Err
    // so the consumer thread can be joined.
    drop(tx);

    consumer_thread.join().expect("consumer thread panicked");

    println!("Fed {chunks} chunks through the consumer.");
    assert!(chunks > 0, "no audio chunks were fed to the consumer");
    Ok(())
}

/// Live microphone test. Ignored by default because it needs an input device
/// and a human to say a wake word (e.g. "ALEXA").
///
/// Override the capture window with `VLC_PIPE_TEST_SECS`:
///
/// ```bash
/// VLC_PIPE_TEST_SECS=30 cargo test --test audio_pipe_test -- --ignored --nocapture
/// ```
#[test]
#[ignore = "opens the default microphone"]
fn live_pipeline_prints_detections() -> anyhow::Result<()> {
    let seconds: u64 = std::env::var("VLC_PIPE_TEST_SECS")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(15);
    let duration = Duration::from_secs(seconds);

    let (capture_tx, capture_rx) = crossbeam_channel::bounded::<Vec<f32>>(10);
    let mut recorder = Recorder::new(capture_tx).context("failed to create recorder")?;
    recorder
        .start()
        .context("failed to start microphone capture")?;
    let input_rate = recorder.sample_rate();
    println!("Capturing at {input_rate} Hz for {seconds}s. Say a wake word (e.g. ALEXA) now...");

    let (consumer_tx, consumer_rx) = crossbeam_channel::bounded::<Vec<f32>>(10);
    let (cmd_tx, _cmd_rx) = tokio::sync::mpsc::channel(8);
    let mut consumer =
        AudioConsumer::init(consumer_rx, input_rate).context("failed to init consumer")?;
    let consumer_thread = std::thread::spawn(move || {
        let _ = consumer.run(cmd_tx);
    });

    // Relay captured chunks into the consumer until the deadline, then close
    // the consumer channel so the consumer thread can finish.
    let deadline = Instant::now() + duration;
    let mut chunks = 0usize;
    let mut samples = 0usize;
    loop {
        let now = Instant::now();
        if now >= deadline {
            break;
        }
        match capture_rx.recv_timeout(deadline.saturating_duration_since(now)) {
            Ok(chunk) => {
                chunks += 1;
                samples += chunk.len();
                if consumer_tx.send(chunk).is_err() {
                    break;
                }
            }
            Err(crossbeam_channel::RecvTimeoutError::Timeout) => break,
            Err(crossbeam_channel::RecvTimeoutError::Disconnected) => break,
        }
    }
    drop(consumer_tx);
    drop(recorder); // dropping the stream stops capture

    consumer_thread.join().expect("consumer thread panicked");

    println!("Live pipeline forwarded {chunks} chunks ({samples} mono samples).");
    assert!(
        chunks > 0,
        "capture produced no chunks; is a microphone available?"
    );
    Ok(())
}
//ctrlc handling,clean up all neatly
