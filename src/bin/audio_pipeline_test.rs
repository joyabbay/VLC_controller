// Temporary binary to run and manually verify the live audio pipeline
// (microphone -> Recorder -> crossbeam channel -> AudioConsumer -> KWS).
//
// Run with:
//   cargo run --bin audio_pipeline_test

fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt::init();
    println!("Starting live audio pipeline. Speak a configured wake word (Ctrl+C to stop)...");
    let (cmd_tx, _cmd_rx) = tokio::sync::mpsc::channel(32);
    let audio_handle = vlc_controller::audio::audio_thread::run(&cmd_tx)?;
    audio_handle
        .consumer_handle
        .join()
        .map_err(|_| anyhow::anyhow!("consumer thread panicked"))?;
    Ok(())
}

/*Observations from test run
1. Using cpuid for SSE4.1 detection is a good idea(gemini suggested check)
2. Audio buffer is full everytime so find means to handle this
3. And error and stdout are being logged into same file for now i guess so check this
a better means is to divert all error logging to tracing
4. I guess for now noise is being unncessarily sent to consumer instead of just actual voice
so we will use something like vad(voice activity detection) to filter out the noise
5. after all the above steps are completed we can then integrate later parts
*/

/* TODOs
1. config for keyword (you can rewrite keyword.txt but no live refresh
shupport as we need to initialize model again)
*/
