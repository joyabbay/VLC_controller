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
    pub const SAFETY_TIMEOUT: Duration = Duration::from_secs(10);
}
