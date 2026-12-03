pub mod audio {
    pub const TARGET_SAMPLE_RATE: usize = 16_000;
    pub const FFT_CHUNK_SIZE: usize = 1024;
}

pub mod kws {
    use std::time::Duration;

    pub const MODEL_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/models/kws");
    pub const ENCODER_FILE: &str = "encoder-epoch-12-avg-2-chunk-16-left-64.onnx";
    pub const DECODER_FILE: &str = "decoder-epoch-12-avg-2-chunk-16-left-64.onnx";
    pub const JOINER_FILE: &str = "joiner-epoch-12-avg-2-chunk-16-left-64.onnx";
    pub const TOKENS_FILE: &str = "tokens.txt";
    pub const KEYWORDS_FILE: &str = "keywords.txt";
    pub const PROVIDER: &str = "cpu";
    pub const NUM_THREADS: i32 = 1;
    pub const CHUNK_SAMPLES: usize = 1600;
    /// Audio duration of one `CHUNK_SAMPLES` chunk at `TARGET_SAMPLE_RATE` (100 ms).
    pub const CHUNK_DURATION: Duration =
        Duration::from_millis((CHUNK_SAMPLES * 1000 / super::audio::TARGET_SAMPLE_RATE) as u64);
    pub const COOL_DOWN_DURATION: Duration = Duration::from_millis(1000);
}

pub mod asr {
    use std::time::Duration;

    pub const MODEL_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/models/asr");
    pub const ENCODER_FILE: &str = "encoder-epoch-99-avg-1-chunk-16-left-128.int8.onnx";
    pub const DECODER_FILE: &str = "decoder-epoch-99-avg-1-chunk-16-left-128.int8.onnx";
    pub const JOINER_FILE: &str = "joiner-epoch-99-avg-1-chunk-16-left-128.int8.onnx";
    pub const TOKENS_FILE: &str = "tokens.txt";
    pub const PROVIDER: &str = "cpu";
    pub const NUM_THREADS: i32 = 2;
    pub const DECODING_METHOD: &str = "greedy_search";
    pub const FEATURE_DIM: i32 = 80;
    pub const RULE1_MIN_TRAILING_SILENCE: f32 = 2.4;
    pub const RULE2_MIN_TRAILING_SILENCE: f32 = 1.2;
    pub const RULE3_MIN_UTTERANCE_LENGTH: f32 = 20.0;
    /// End the command after this much continuous silence.
    pub const SILENCE_TIMEOUT: Duration = Duration::from_millis(800);
    /// Hard cap on how long a single command capture may run.
    pub const MAX_CAPTURE_DURATION: Duration = Duration::from_secs(5);
}

pub mod vad {
    pub const MODEL_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/models/vad");
    pub const MODEL_FILE: &str = "silero_vad.onnx";
    pub const PROVIDER: &str = "cpu";
    pub const NUM_THREADS: i32 = 1;
    /// Speech probability above which a window counts as speech.
    pub const THRESHOLD: f32 = 0.5;
    /// Kept short: the consumer does its own silence timing (`asr::SILENCE_TIMEOUT`).
    pub const MIN_SILENCE_DURATION: f32 = 0.25;
    pub const MIN_SPEECH_DURATION: f32 = 0.25;
    pub const MAX_SPEECH_DURATION: f32 = 20.0;
    /// Silero VAD expects 512-sample windows at 16 kHz.
    pub const WINDOW_SIZE: i32 = 512;
    pub const BUFFER_SIZE_SECONDS: f32 = 30.0;
}
