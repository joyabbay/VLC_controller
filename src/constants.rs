pub mod audio {
    pub const TARGET_SAMPLE_RATE: usize = 16_000;
    pub const FFT_CHUNK_SIZE: usize = 512;
    /// Bounded crossbeam channel capacity (~1.3–2.7 s even at small 64–128 frame
    /// OS audio callbacks) so model init or offline ASR decode never drops chunks.
    pub const CAPTURE_CHANNEL_CAPACITY: usize = 1024;
}

pub mod kws {
    use std::time::Duration;

    pub const MODEL_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/models/kws");
    pub const ENCODER_FILE: &str = "encoder-epoch-12-avg-2-chunk-16-left-64.onnx";
    pub const DECODER_FILE: &str = "decoder-epoch-12-avg-2-chunk-16-left-64.onnx";
    pub const JOINER_FILE: &str = "joiner-epoch-12-avg-2-chunk-16-left-64.onnx";
    pub const TOKENS_FILE: &str = "tokens.txt";
    pub const KEYWORDS_FILE: &str = "keywords.txt";
    pub const KEYWORDS_THRESHOLD: f32 = 0.35;
    pub const PROVIDER: &str = "cpu";
    pub const NUM_THREADS: i32 = 1;
    /// 32 ms at 16 kHz — matches Silero VAD's 512-sample window 1:1.
    pub const CHUNK_SAMPLES: usize = 512;
    /// Audio duration of one `CHUNK_SAMPLES` chunk at `TARGET_SAMPLE_RATE` (32 ms).
    pub const CHUNK_DURATION: Duration =
        Duration::from_millis((CHUNK_SAMPLES * 1000 / super::audio::TARGET_SAMPLE_RATE) as u64);
    /// Post-capture cooldown (~350 ms) in 16 kHz samples to allow rapid consecutive commands.
    pub const COOL_DOWN_DURATION: Duration = Duration::from_millis(350);
    pub const COOL_DOWN_SAMPLES: usize =
        (super::audio::TARGET_SAMPLE_RATE * COOL_DOWN_DURATION.as_millis() as usize) / 1000;
    /// Extra guard (in seconds) trimmed after the wake word's final token timestamp
    /// so stretched vowel tails on the wake word do not bleed into VAD or ASR.
    pub const WAKE_WORD_TAIL_GUARD_SECS: f32 = 0.15;
}

pub mod asr {
    use std::time::Duration;

    pub const MODEL_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/models/sense_voice");
    pub const MODEL_FILE: &str = "model.int8.onnx";
    pub const TOKENS_FILE: &str = "tokens.txt";
    pub const LANGUAGE: &str = "en";
    pub const USE_ITN: bool = true;
    pub const PROVIDER: &str = "cpu";
    pub const NUM_THREADS: i32 = 4;
    pub const DECODING_METHOD: &str = "greedy_search";
    pub const FEATURE_DIM: i32 = 80;
    /// Rolling 32 ms chunks kept during `Listening` (~512 ms ceiling); sliced
    /// dynamically to only the samples occurring after the wake word ends.
    pub const PRE_BUFFER_CHUNKS: usize = 16;
    /// How long to wait for the user to start speaking after the wake word.
    pub const INITIAL_SPEECH_TIMEOUT: Duration = Duration::from_millis(1500);
    pub const INITIAL_SPEECH_TIMEOUT_SAMPLES: usize =
        (super::audio::TARGET_SAMPLE_RATE * INITIAL_SPEECH_TIMEOUT.as_millis() as usize) / 1000;
    /// End the command after this much continuous silence once speech has started.
    pub const SILENCE_TIMEOUT: Duration = Duration::from_millis(256);
    pub const SILENCE_TIMEOUT_SAMPLES: usize =
        (super::audio::TARGET_SAMPLE_RATE * SILENCE_TIMEOUT.as_millis() as usize) / 1000;
    /// Hard cap on how long a single command capture may run.
    pub const MAX_CAPTURE_DURATION: Duration = Duration::from_millis(3500);
    pub const MAX_CAPTURE_SAMPLES: usize =
        (super::audio::TARGET_SAMPLE_RATE * MAX_CAPTURE_DURATION.as_millis() as usize) / 1000;
}

pub mod vad {
    pub const MODEL_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/models/vad");
    pub const MODEL_FILE: &str = "silero_vad.onnx";
    pub const PROVIDER: &str = "cpu";
    pub const NUM_THREADS: i32 = 1;
    /// Speech probability above which a window counts as speech (0.42 balances quiet commands vs. ambient bleed).
    pub const THRESHOLD: f32 = 0.42;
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
