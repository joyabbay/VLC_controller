pub mod audio {
    pub const TARGET_SAMPLE_RATE: usize = 16_000;
    pub const FFT_CHUNK_SIZE: usize = 1024;
    /// Bounded crossbeam channel capacity (~2.5 s at 10 ms/chunk) so startup
    /// model loading doesn't drop chunks before the consumer thread starts.
    pub const CAPTURE_CHANNEL_CAPACITY: usize = 256;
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
    pub const HOTWORDS_FILE: &str = "hotwords.txt";
    pub const PROVIDER: &str = "cpu";
    pub const NUM_THREADS: i32 = 4;
    pub const DECODING_METHOD: &str = "modified_beam_search";
    pub const MAX_ACTIVE_PATHS: i32 = 4;
    pub const HOTWORDS_SCORE: f32 = 1.5;
    pub const FEATURE_DIM: i32 = 80;
    pub const RULE1_MIN_TRAILING_SILENCE: f32 = 3.0;
    pub const RULE2_MIN_TRAILING_SILENCE: f32 = 1.2;
    pub const RULE3_MIN_UTTERANCE_LENGTH: f32 = 20.0;
    /// How many 100 ms chunks to keep in a rolling pre-buffer during `Listening`
    /// and replay into ASR when a wake word fires (~600 ms).
    pub const PRE_BUFFER_CHUNKS: usize = 6;
    /// How long to wait for the user to start speaking after the wake word.
    pub const INITIAL_SPEECH_TIMEOUT: Duration = Duration::from_secs(3);
    /// End the command after this much continuous silence once speech has started.
    pub const SILENCE_TIMEOUT: Duration = Duration::from_millis(450);
    /// Shorter silence guard when VAD is quiet and an unambiguous command is
    /// already parsed from the partial transcript.
    pub const EARLY_DISPATCH_SILENCE: Duration = Duration::from_millis(150);
    /// Hard cap on how long a single command capture may run.
    pub const MAX_CAPTURE_DURATION: Duration = Duration::from_secs(5);
    /// Trailing silence (0.3 s) fed before `input_finished()` so streaming Zipformer
    /// flushes right-context frames on short commands.
    pub const TAIL_PADDING_SAMPLES: usize = (super::audio::TARGET_SAMPLE_RATE * 3) / 10;
}

pub mod vad {
    pub const MODEL_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/models/vad");
    pub const MODEL_FILE: &str = "silero_vad.onnx";
    pub const PROVIDER: &str = "cpu";
    pub const NUM_THREADS: i32 = 1;
    /// Speech probability above which a window counts as speech.
    pub const THRESHOLD: f32 = 0.35;
    /// Kept short so `vad.detected()` drops promptly when the user stops speaking.
    pub const MIN_SILENCE_DURATION: f32 = 0.1;
    pub const MIN_SPEECH_DURATION: f32 = 0.1;
    pub const MAX_SPEECH_DURATION: f32 = 20.0;
    /// Silero VAD expects 512-sample windows at 16 kHz.
    pub const WINDOW_SIZE: i32 = 512;
    pub const BUFFER_SIZE_SECONDS: f32 = 30.0;
}

pub mod parser {
    /// VLC's `rc.lua` volume scale maps 0..=1024 where 256 is 100%.
    pub const RC_VOLUME_100_PERCENT: u32 = 256;
    /// Maximum spoken volume percentage supported by `rc.lua` (400% = 1024).
    pub const MAX_VOLUME_PERCENT: u32 = 400;
    /// Minimum Jaro-Winkler similarity required to fuzzy-correct an ASR word.
    pub const FUZZY_THRESHOLD: f64 = 0.89;
    /// Only fuzzy-correct words at least this long to avoid short-word false positives.
    pub const FUZZY_MIN_WORD_LEN: usize = 5;
}
