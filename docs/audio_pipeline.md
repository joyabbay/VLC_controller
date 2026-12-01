# Audio pipeline notes

Compact reference for the microphone → resampler → keyword-spotting work done so far.

## Goal

Run a cheap keyword spotter (KWS) continuously. When a wake word is detected, pause/stop KWS and activate the more expensive transcription model for a fixed listening window, parse the command, execute it, then return to KWS.

```text
microphone
   │
   ▼
CPAL callback / Recorder
   │  convert device samples to f32
   │  downmix to mono in non-test builds
   ▼
crossbeam channel
   │
   ▼
consumer thread (planned)
   │  StreamingResampler: arbitrary chunk size → 16 kHz mono
   ▼
KWS: 100 ms chunks → decode → result → reset
   │
   ▼
wake word detected → transcription/command phase
```

Current status: capture, WAV helpers, resampling, and a KWS test are implemented. The production consumer loop is not wired up yet.

---

## Build modes

| Area | Test build (`cargo test`) | Non-test build (`cargo build/run`) |
|---|---|---|
| Capture buffer | `Arc<Mutex<Vec<f32>>>` | `crossbeam_channel::Sender<Vec<f32>>` |
| Sample layout | Keeps the original interleaved multichannel f32 data so the recorded WAV has the device's real channel count | Downmixes each interleaved frame to one mono f32 sample |
| Overflow behavior | Stops appending after `MAX_BUFFER_SIZE` (`48_000 * 60 * 10` samples) | `try_send()` drops a chunk and prints a warning; never blocks the audio callback |
| Main use | Record/inspect WAV files and run offline KWS tests | Feed live mono chunks into the voice pipeline |

The device config is read in `Recorder::start()` and overrides the placeholder values in the constructors. The observed default device in this environment was `48000 Hz, 2 channels, F32`.

---

## `src/audio/capture.rs`

### `Recorder`

Fields:

- `buffer`
  - Test: shared `Arc<Mutex<Vec<f32>>>` holding interleaved samples.
  - Non-test: `crossbeam_channel::Sender<Vec<f32>>` sending mono chunks.
- `stream`
  - Holds the active `cpal::Stream`. Dropping it stops capture.
- `duration`
  - Test-only bounded recording duration.
- `channels`, `sample_rate`, `sample_format`
  - Actual device configuration after `start()`.

### `sample_to_f32<T>(sample: T) -> f32`

Uses CPAL's `FromSample` trait to convert any supported device sample type into normalized `f32`. This is used for both test WAV recording and production downmixing.

### `append_samples` — test version

```rust
fn append_samples<T>(data: &[T], buffer: &Arc<Mutex<Vec<f32>>>, _channels: usize)
```

Locks the shared buffer, converts samples to f32, and appends them without changing channel layout. A poisoned lock is ignored instead of panicking inside the audio callback. The buffer is capped by `MAX_BUFFER_SIZE`.

### `append_samples` — non-test version

```rust
fn append_samples<T>(data: &[T], sender: &Sender<Vec<f32>>, channels: usize)
```

Converts each sample to f32, groups the interleaved data with `.chunks_exact(channels)`, averages each frame into one mono sample, then sends the chunk with `try_send()`.

Example for stereo:

```text
input:   [L0, R0, L1, R1, ...]
output:  [(L0 + R0) / 2, (L1 + R1) / 2, ...]
```

`try_send()` is intentional: audio callbacks are real-time-ish and must not block while waiting for a slower consumer.

### `log_stream_error(error: cpal::Error)`

Prints CPAL stream errors without stopping the process.

### `Recorder::new(channel)` — non-test constructor

Creates a recorder with a channel sender. Initial values (`2` channels, `44100 Hz`, `F32`) are placeholders; `start()` replaces them with the default device config.

### `Recorder::init_with_duration(duration)` — test constructor

Creates the test buffer and optional recording duration. Used by the WAV recording test.

### `Recorder::start() -> anyhow::Result<()>`

1. Fails if already started.
2. Gets the default host and default input device.
3. Reads the device's default input config.
4. Stores the real sample rate, channel count, and sample format.
5. Builds a typed CPAL input stream using a macro that supports:
   `I8`, `I16`, `I24`, `I32`, `I64`, `U8`, `U16`, `U24`, `U32`, `U64`, `F32`, `F64`.
6. Calls `stream.play()` and stores the stream.
7. In tests, sleeps for `duration` and then drops the stream to stop recording.

### `Recorder::sample_rate() -> u32`

Returns the sample rate discovered from the device. The consumer should use this to construct the resampler.

### `enumerate_devices()` — test-only

Iterates over available CPAL hosts, prints each default input device config, or reports that no default input device exists.

### Tests

- `print_devices`
  - Calls `enumerate_devices()`.
- `record_wav`
  - Records 20 seconds, then writes the captured interleaved f32 samples to `tests/test_nil.wav` as a 32-bit float WAV using the recorder's real channel count.

---

## `src/audio/format.rs`

### `read_wav_mono_f32(path) -> anyhow::Result<(Vec<f32>, u32)>`

Opens a WAV file and returns `(mono_samples, sample_rate)`.

Important details:

- Hound requires the requested sample type to match the file's stored format. Reading integer PCM as `f32` silently produced zero samples, so the reader now branches on `(sample_format, bits_per_sample)`.
- Supported formats:
  - Float 32-bit
  - Int 8-bit: divide by `128`
  - Int 16-bit: divide by `32_768`
  - Int 24-bit: divide by `8_388_608`
  - Int 32-bit: divide by `2_147_483_648`
- Multichannel files are downmixed by averaging each interleaved frame.
- Mono files are returned unchanged.

### `write_wav_mono(input_path, output_path) -> anyhow::Result<()>`

Reads a WAV with `read_wav_mono_f32()`, then writes a mono 32-bit float WAV to `output_path`.

### Tests

- `read_test_wav_file`
  - Reads `tests/test.wav` and prints its sample rate.
- `write_test_wav_file`
  - Writes a mono version to `tests/test_mono_nil.wav`.

---

## `src/audio/resample.rs`

Constants:

```rust
const TARGET_SAMPLE_RATE: usize = 16_000;
const FFT_CHUNK_SIZE: usize = 1024;
```

KWS expects 16 kHz mono audio. Rubato's FFT resampler needs fixed-size input chunks, so the streaming wrapper buffers partial input.

### `StreamingResampler`

Fields:

- `resampler: Option<Fft<f32>>`
  - `None` when input is already 16 kHz, so audio passes through unchanged.
- `pending: Vec<f32>`
  - Samples waiting until there is enough data for Rubato's next input chunk.
- `frames_to_trim: usize`
  - Remaining leading warm-up frames to discard once at stream start.

### `StreamingResampler::new(input_rate) -> anyhow::Result<Self>`

Creates a mono resampler:

- If `input_rate == 16_000`, returns a pass-through instance.
- Otherwise creates:

```rust
Fft::<f32>::new(
    input_rate as usize,
    TARGET_SAMPLE_RATE,
    FFT_CHUNK_SIZE,
    1,              // mono
    FixedSync::Both,
)?
```

It stores `resampler.output_delay()` in `frames_to_trim`.

### `StreamingResampler::process_chunk(input) -> anyhow::Result<Vec<f32>>`

Main streaming entry point.

1. Passes input through unchanged if already at 16 kHz.
2. Appends incoming samples to `pending`.
3. While there are enough samples for `resampler.input_frames_next()`:
   - drains one full input chunk,
   - runs Rubato,
   - trims startup delay if needed,
   - appends output to the result.
4. Returns the produced 16 kHz samples. It can return an empty vector because the samples may still be in `pending`.

### `StreamingResampler::flush() -> anyhow::Result<Vec<f32>>`

Processes the final partial chunk when the stream ends.

It pads `pending` with silence to a full Rubato input chunk and uses:

```rust
Indexing {
    partial_len: Some(valid),
    ..Default::default()
}
```

This tells Rubato how many samples were real. It then trims startup delay if that has not finished yet.

### `trim_startup_delay(frames_to_trim, samples)`

Rubato's FFT resampler introduces a short startup delay because its filters need past/future context. Early output frames can be silence or partially formed audio.

Rubato reports this as `output_delay()`. `trim_startup_delay()` removes that many frames from the beginning of the output:

```rust
let trim = (*frames_to_trim).min(samples.len());
samples.drain(..trim);
*frames_to_trim -= trim;
```

If the delay is larger than one produced chunk, the remainder is carried to the next call:

```text
frames_to_trim = 600
first output chunk  = 400 → trim 400, remaining 200
second output chunk = 400 → trim 200, remaining 0
```

At 16 kHz, a 512-frame delay is about 32 ms. Not trimming it would add leading silence and shift KWS timestamps.

The batch function below does not need this manual step because Rubato's `process_all()` trims the delay internally.

### `process_full_chunk(resampler, samples, indexing)`

Small helper around Rubato:

1. Wraps mono samples in `SequentialSliceOfVecs`.
2. Calls `resampler.process(...)`.
3. Returns `output.take_data()` as a plain `Vec<f32>`.

Used by both `process_chunk()` and `flush()`.

### `resample_to_16khz(mono_samples, original_sample_rate)` — `#[cfg(test)]`

Original batch/test resampler. Takes a complete in-memory clip, uses `process_all()`, and returns the whole 16 kHz clip. Kept for offline tests and WAV inspection.

### Tests

- `resample_test_wav_to_16khz`
  - Reads `tests/test.wav`, converts it to mono, batch-resamples to 16 kHz, and checks output length within 1% of the expected value.

The streaming path was also verified during development with odd-sized chunks to exercise `pending`, but the current checked-in test file covers the batch helper.

Earlier discussion mentioned function-style wrappers `make_streaming_resampler()` and free `process_chunk(resampler, input)`. The current file exposes the methods directly: call `StreamingResampler::new(rate)` and `resampler.process_chunk(input)`.

---

## `src/audio/kws.rs`

Everything in this file is currently `#[cfg(test)]`.

Constants:

- `SAMPLE_RATE = 16_000`
- `CHUNK_MS = 100`
- `CHUNK_SAMPLES = 1600`
- `MODEL_DIR = models/sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01`
- `TEST_WAV_16K = tests/test_16k.wav`
- `TEST_WAV_FALLBACK = tests/alexa_test_audio/3_keyword_multiple.wav`

### `test_wav_samples() -> anyhow::Result<Vec<f32>>`

Chooses `tests/test_16k.wav` if it exists; otherwise uses the fallback Alexa fixture. Reads it with `read_wav_mono_f32()`. If the file is not already 16 kHz, it resamples with the batch `resample_to_16khz()` helper.

### `test_keyword_spotter_config() -> KeywordSpotterConfig`

Builds the sherpa-onnx config:

- transducer encoder/decoder/joiner ONNX files from `MODEL_DIR`
- `tokens.txt`
- `keywords.txt`
- CPU provider
- one thread

### `print_result(kws, stream)`

Calls `kws.get_result(stream)`.

- Ignores empty keyword results.
- Uses the last token timestamp as the detection time, falling back to `result.start_time`.
- Prints:

```text
Detected 'KEYWORD' at X.XXs (token timestamps: [...])
```

- Calls `kws.reset(stream)` after a detection so the stream can be reused.

The sherpa-onnx Rust field is `result.timestamps`.

### `detect_keywords(samples) -> anyhow::Result<()>`

1. Creates a `KeywordSpotter` from the test config.
2. Creates an `OnlineStream`.
3. Feeds audio in 100 ms chunks using:

```rust
stream.accept_waveform(SAMPLE_RATE as i32, chunk);
```

The `as i32` cast is required by the sherpa-onnx API.

4. Only decodes while:

```rust
while kws.is_ready(&stream) {
    kws.decode(&stream);
    print_result(&kws, &stream);
}
```

This guard avoids the native error seen when decoding before enough frames are available:

```text
GetFrames:225 0 + 45 > 9
```

5. After the audio loop, feeds 0.5 seconds of silence as tail padding, calls `input_finished()`, and drains any final ready decodes.

### Tests

- `detect_keywords_in_wav_file`
  - Loads samples, prints length/sample rate/chunk size, then calls `detect_keywords()`.

An earlier development run detected:

```text
Detected 'ALEXA' at 0.84s (token timestamps: [0.32, 0.48, 0.56, 0.84])
```

The exact detections depend on which fixture is used.

---

## `src/audio/audio_thread.rs` and `src/audio/consumer.rs`

- `audio_thread.rs` is currently empty.
- `consumer.rs` contains only an incomplete `AudioConsumer` skeleton with a receiver, sample rate, and Rubato resampler field.

The diagram at the top describes the intended production flow, not a fully implemented consumer thread yet.

---

## Dependencies added

```toml
sherpa-onnx = "2.0.3"
crossbeam-channel = "0.5.17"
```

Existing audio dependencies:

```toml
cpal = "0.18.2"
rubato = "5.1.0"
hound = "3.5.1"
```

---

## Verification commands

```bash
cargo check --all-targets
cargo test audio::kws -- --nocapture
cargo test audio::format -- --nocapture
cargo test audio::resample -- --nocapture
cargo test audio::capture::tests::print_devices -- --nocapture
```

`cargo check --all-targets` passes with dead-code warnings, which are expected while the production consumer is still a skeleton.

---

## Important caveats / next work

- Non-test capture sends device-sized chunks; it does not force 100 ms chunks. 100 ms slicing happens in the KWS loop.
- `Recorder::new()` starts with placeholder config values; always use `sample_rate()` after `start()` to configure downstream resampling.
- Test WAV recording intentionally preserves multichannel interleaved f32 samples. Mono conversion is for the production path and offline WAV helpers.
- KWS is currently test-only; production decode/result handling still needs to move into the consumer thread.
- `resample_to_16khz()` is `#[cfg(test)]`; live audio must use `StreamingResampler`.
- The 20-second microphone recording test exists but is not part of routine verification.
- Next step: after a keyword detection, stop/pause KWS, run the transcription model for a fixed duration, parse the command, execute it, then reset/resume KWS.
