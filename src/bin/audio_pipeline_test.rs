// Temporary binary to run and manually verify the live audio pipeline
// (microphone -> Recorder -> crossbeam channel -> AudioConsumer -> KWS).
//
// Run with:
//   cargo run --bin audio_pipeline_test

fn main() -> anyhow::Result<()> {
    println!("Starting live audio pipeline. Speak a configured wake word (Ctrl+C to stop)...");
    vlc_controller::audio::audio_thread::run()
}


/*Observations from test run*
1. Using cpuid for SSE4.1 detection is a good idea(gemini suggested check)
2. Audio buffer is full everytime so find means to handle this
3. And error and stdout are being logged into same file for now i guess so check this
a better means is to divert all error logging to tracing
/


