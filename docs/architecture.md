# VLC Controller — Audio & Control Architecture

This document covers two designs for the `vlc_controller` voice pipeline:

- **Current Architecture** — how `vlc_controller` captures audio, detects wake words, endpoints speech, runs offline ASR, and dispatches commands to VLC today.
- **Updated Architecture (Target)** — a **Single-Producer, Multi-Consumer (SPMC)** 16 kHz sample ring-buffer design for purely local offline (batch) ASR (`KeywordSpotter` + `Silero VAD` + `SenseVoice`), eliminating per-chunk heap allocations, pre-buffer splicing, and single-thread stalls.

---

## 1. Current Architecture

### 1.1 High-Level Data Flow

```text
Microphone (OS audio server: PipeWire / ALSA)
  │
  ▼
CPAL real-time callback                      [src/audio/capture.rs]
  prefers 16 kHz mono; converts & downmixes to Vec<f32>
  │
  │  crossbeam_channel::bounded(1024), try_send(Vec<f32>)
  ▼
StreamingResampler                           [src/audio/resample.rs]
  passthrough @ 16 kHz, or rubato::Fft (chunk = 512)
  │
  ▼
input_accum: Vec<f32>                        [src/audio/consumer.rs]
  drains 512-sample (32 ms) chunks
  │
  ▼
PipelineState?
  │
  ├── Listening
  │     │
  │     ├──► pre_buffer: VecDeque<Vec<f32>>
  │     │      16 × 512 samples (512 ms rolling)
  │     │
  │     └──► Zipformer KWS (sherpa-onnx), threshold = 0.35
  │            │
  │            │  wake word detected:
  │            │  slice post-wake-word tail (+150 ms guard)
  │            ▼
  │          start_capture_with_tail()
  │            warm VAD on tail, switch to Capturing
  │
  └── Capturing
        │
        ▼
      asr_samples: Vec<f32> + Silero VAD (512-sample windows)
        │
        ├── 1.5 s initial silence (no speech)
        │     ──► skip ASR, finish_capture()
        │
        └── 256 ms silence after speech, or 3.5 s max cap
              │
              ▼
            SenseVoice OfflineRecognizer (int8)
              synchronous batch decode (~25–30 ms)
              │
              ▼
            Natural-language parser          [src/parser.rs]
              normalize -> exact rules -> Jaro-Winkler fuzzy pass
              │
              │  tokio::sync::mpsc::channel(32)
              │  blocking_send(VlcCommand)
              ▼
            PipeClient                       [src/vlc/pipe/mod.rs]
              writes rc commands to vlc stdin
```

---

### 1.2 Thread & Process Model

| Execution Context | Source / Command | Responsibility |
| :--- | :--- | :--- |
| **CPAL audio callback thread** | `src/audio/capture.rs` | Real-time OS audio thread. Converts samples to `f32`, averages multi-channel frames to mono, allocates a `Vec<f32>`, and pushes via `try_send`. |
| **Audio consumer thread** | `src/audio/audio_thread.rs`, `src/audio/consumer.rs` | Single `std::thread` running resampling, 32 ms chunking, KWS (`Listening`), Silero VAD + sample buffering (`Capturing`), synchronous SenseVoice inference, and command parsing. |
| **Tokio async main task** | `src/bin/vlc_pipes.rs`, `src/vlc/pipe/mod.rs` | Receives `VlcCommand` over `tokio::sync::mpsc`, formats `rc` text commands (`play\n`, `seek +10\n`, `volume 128\n`), and flushes them to VLC's piped `stdin`. |
| **Tokio VLC output logger** | `src/vlc/pipe/mod.rs` | Reads lines from VLC's `stdout` asynchronously and forwards them to `tracing`. |
| **Child `vlc` process** | `vlc --extraintf rc` | External VLC media player instance controlled via stdio pipes. |

---

### 1.3 Pipeline State Machine & Timing Constants

Configured in `src/constants.rs` and executed in `src/audio/consumer.rs`.

#### `PipelineState::Listening`

- Operates on `512`-sample (**32 ms** at 16 kHz) chunks (`kws::CHUNK_SAMPLES = 512`).
- Maintains a rolling `pre_buffer` of the last `16` chunks (`8,192` samples = **512 ms**).
- Feeds `KeywordSpotter` (`sherpa-onnx-kws-zipformer-gigaspeech-3.3M`, `KEYWORDS_THRESHOLD = 0.35`) while tracking `kws_samples_fed`.
- When a wake word fires outside the post-capture cooldown (**350 ms** = `5,600` samples):
  1. Computes how many samples in `pre_buffer` occurred after `kw_end_secs + WAKE_WORD_TAIL_GUARD_SECS` (`0.15 s`).
  2. Recreates `kws_stream` (`kws_samples_fed = 0`) so timestamps remain zero-aligned for future detections.
  3. Copies only that post-wake-word tail into `asr_samples` and runs `feed_vad_tail()` to check whether speech is actively ongoing at the end of the tail (e.g., `"Alexa play"` spoken in one breath).

#### `PipelineState::Capturing`

KWS is paused. Incoming `512`-sample chunks are appended to `asr_samples` and evaluated by **Silero VAD**:

| VAD Parameter | Value | Purpose |
| :--- | :--- | :--- |
| `vad::THRESHOLD` | `0.42` | Balances quiet voice commands against ambient room bleed |
| `vad::MIN_SPEECH_DURATION` | `0.1 s` | Minimum active speech before `vad.detected()` triggers |
| `vad::MIN_SILENCE_DURATION` | `0.1 s` | Hysteresis before `vad.detected()` drops after speech |
| `vad::WINDOW_SIZE` | `512` | Exact 32 ms Silero frame size at 16 kHz |

**Endpoint conditions** (sample-counted at 16 kHz):

- **No speech heard:** `asr_silent_samples >= 24,000` (**1,500 ms**, `INITIAL_SPEECH_TIMEOUT`) — skips SenseVoice and returns to `Listening`.
- **Speech heard, then silence:** `asr_silent_samples >= 4,096` (**256 ms**, `SILENCE_TIMEOUT`) — runs SenseVoice batch decode on `asr_samples`.
- **Hard duration cap:** `asr_captured_samples >= 56,000` (**3,500 ms**, `MAX_CAPTURE_DURATION`) — runs SenseVoice if speech was heard.

**Command resolution:** `VlcCommand::from_speech(&text)` normalizes tokens, collapses compounds (`full screen`, `un mute`), runs ordered intent/number/duration rules, falls back to Jaro-Winkler (`>= 0.89`) fuzzy matching on safe keywords, and dispatches to `PipeClient`.

---

### 1.4 Bottlenecks & Structural Limitations

1. **Five separate heap buffers along the hot path**
   The `cpal` callback allocates a `Vec<f32>` on every OS audio callback (every 1.3–10 ms). Audio is repeatedly copied across containers:

   ```text
   cpal Vec<f32>
     -> crossbeam_channel<Vec<f32>>
     -> StreamingResampler::pending
     -> AudioConsumer::input_accum
     -> pre_buffer: VecDeque<Vec<f32>>
     -> asr_samples: Vec<f32> + vad_accum: Vec<f32>
   ```

   Allocating inside the real-time `cpal` callback risks allocator contention under system load.

2. **Relative splicing instead of a global sample clock**
   Because `pre_buffer`, `kws_stream`, and `asr_samples` are disconnected containers, recovering words spoken right after `"Alexa"` requires manually synchronizing `kws_samples_fed`, stream resets, and `VecDeque` tail slicing.

3. **Single consumer thread coupling (no barge-in, blocked drain during decode)**
   KWS, VAD, and SenseVoice share one loop. While `Capturing` or running `transcribe_captured()`, KWS is offline (so the user cannot barge in with a new wake word) and incoming chunks queue up in `crossbeam_channel`.

4. **Write-only VLC pipe (`stdin`)**
   `PipeClient` spawns its own child `vlc` process and cannot query VLC's current volume (needed for automatic wake-word audio ducking) or attach to an already-running VLC instance.

---

## 2. Updated Architecture — SPMC Shared Sample Ring Buffer

### 2.1 Core Design Principles

`vlc_controller` operates in **purely local offline (batch) ASR** mode (`Zipformer KWS` + `Silero VAD` + `SenseVoice OfflineRecognizer`, no cloud round-trip):

1. **One pre-allocated 16 kHz mono `f32` shared ring buffer (`SharedAudioRing`)**
   - Sized to `262,144` (`2^18`) samples = **16.384 seconds** (`1.0 MiB` of `f32`).
   - Stores **post-resampled 16 kHz mono `f32`** samples — the exact format consumed by `KeywordSpotter`, `VoiceActivityDetector`, and `OfflineRecognizer` in `sherpa-onnx`.
   - Indexed by a monotonically increasing `u64` sample counter (`write_index`) that never resets for the lifetime of the process (`u64` at 16 kHz takes >36 million years to overflow).

2. **Start directly at `end_index` (zero pre-roll waste)**
   - With no secondary cloud wake-word verification, local ASR starts reading directly at `end_index` (the exact 16 kHz sample after `"Alexa"` + `150 ms` vowel tail guard).
   - Avoids ~600–800 ms of redundant wake-word inference and prevents `"Alexa"` from ever entering SenseVoice.

3. **Pinned `[end_index .. endpoint_index]` slice until VAD endpoints**
   - SenseVoice is a non-streaming (offline) model requiring the full spoken command as one contiguous slice.
   - `end_index` stays valid inside the 16.38-second ring while the VAD cursor advances to `endpoint_index` (max command capture is `3.5 s`, leaving `>12.5 s` of overwrite safety margin).

4. **Lock-free real-time capture & decoupled batch ASR worker**
   - The `cpal` callback writes raw mono samples into a lock-free SPSC ring buffer (`rtrb` / atomic ring) with **zero heap allocations**.
   - SenseVoice runs on a dedicated **ASR worker thread** notified with `(end_index, endpoint_index)`, keeping KWS and VAD continuously responsive and enabling **wake-word barge-in**.

---

### 2.2 Updated System Diagram

```text
Microphone (CPAL input stream)
  │
  │  zero-alloc write into lock-free SPSC raw buffer
  ▼
Producer / resampler thread
  passthrough @ 16 kHz, or rubato::Fft
  │
  │  writes 16 kHz mono f32, advances AtomicU64 write_index
  ▼
┌──────────────────────────────────────────────┐
│ SharedAudioRing (SPMC)                       │
│ 262,144 f32 samples (~16.4 s / 1.0 MiB)      │
│ monotonic u64 sample timeline                │
└──────────────────────────────────────────────┘
  │
  ├──► Consumer 1: kws_cursor (512-sample / 32 ms windows)
  │      Always-on KWS (Zipformer 3.3M)
  │        │
  │        │  WakeEvent { begin_index, end_index }
  │        ▼
  └──► Consumer 2: vad_cursor = end_index
         Capture coordinator / VAD endpointer
         bursts [end_index .. write_index], then follows live
           │
           ├── 1.5 s silence & no speech
           │     ──► drop session (0 ASR CPU)
           │
           └── speech + 256 ms silence ──► endpoint_index
                 │
                 │  TranscribeJob { end_index, endpoint_index }
                 ▼
               Dedicated SenseVoice worker thread
                 copies ring[end_index .. endpoint_index]
                 into reusable scratch Vec<f32>
                 │
                 │  transcript (~25 ms)
                 ▼
               Parser (src/parser.rs) ──► VlcCommand
                 │
                 │  mpsc::Sender<VlcCommand>
                 ▼
               VLC backend (PipeClient / MPRIS2 D-Bus)
```

---

### 2.3 Sample Timeline & Cursor Lifecycle

**Participants:**
- `P` — Producer (16 kHz ring writer)
- `R` — `SharedAudioRing` (`u64` sample indices)
- `K` — Consumer 1 (`KeywordSpotter`)
- `V` — Consumer 2 (`Silero VAD` endpointer)
- `A` — Consumer 3 (`SenseVoice` worker thread)
- `C` — VLC backend

```text
LOOP: continuous audio capture
  P -> R   write_samples(&[f32]), advances write_index
  R -> K   read 512 samples at kws_cursor

EVENT: user says "Alexa ... set volume to fifty"
       KWS detects "ALEXA" at write_index = W

  K -> V   WakeEvent { begin_index, end_index }
           (end_index = token_end + 2,400 guard samples)
  K        reset KWS stream; kws_origin_index = kws_cursor
           (keeps running for barge-in)

  V        vad_cursor starts at end_index
           bursts backlog [end_index .. W], then follows write_index

LOOP: until silence endpoint or timeout
  R -> V   read 512 samples at vad_cursor

EVENT: 256 ms post-speech silence reached at endpoint_index

  V -> A   TranscribeJob { start: end_index, end: endpoint_index }
  A -> R   copy_range(end_index..endpoint_index, &mut scratch)
  A        SenseVoice offline decode (~25 ms) -> "Set volume to 50%."
  A -> C   VlcCommand::SetVolume(128)
```

---

### 2.4 Memory Layout & Index Math

The ring uses a power-of-two capacity of `2^18 = 262,144` samples (`16.384 s` at `16,000 Hz`, `1.0 MiB` of `f32`).

```text
Monotonic timeline (u64), left to right:

──┬─────────────┬──────────┬──────────────────────────┬───────────────┬────► time
  │   "ALEXA"   │  150 ms  │  "set volume to fifty"   │               │
  │             │  guard   │       + 256 ms           │               │
begin_index  token_end  end_index               endpoint_index   write_index
                           │◄─── SenseVoice slice ───►│
                           ▲                          ▲
                      pinned start            VAD silence trigger
```

#### Slot Mapping

Single bitwise `AND` (no modulo division):

```rust
let slot = (sample_index as usize) & (CAPACITY - 1);
```

#### Computing `end_index` Without Drift

1. When a KWS `OnlineStream` is created or reset, record `kws_origin_index: u64 = kws_cursor`.
2. When `kws.get_result()` triggers:

   ```rust
   let kw_end_secs = result.start_time + result.timestamps.last().copied().unwrap_or(0.0);
   let offset_samples = ((kw_end_secs + WAKE_WORD_TAIL_GUARD_SECS) * 16_000.0).round() as u64;
   let end_index = (kws_origin_index + offset_samples).min(write_index);
   ```

3. Reset KWS cleanly for the next utterance:

   ```rust
   kws_stream = kws.create_stream();
   kws_origin_index = kws_cursor;
   ```

#### Overrun Verification & Concurrency Safety

- **Overrun check:** Before reading `[start .. end]`, verify `write_index.saturating_sub(start) <= CAPACITY as u64`. Because `CAPACITY` is `16.38 s` and `MAX_CAPTURE_DURATION` is `3.5 s`, `write_index - end_index` is at most `~3.6 s` (`~57,600` samples << `262,144`), ensuring `end_index` is never overwritten during an active capture.
- **Lock-free SPMC reads:**
  - The single writer populates `buffer[slot]` cells first, then publishes `write_index.store(new_write_index, Ordering::Release)` and notifies a `Condvar` for sleeping readers.
  - Multiple readers load `let available = write_index.load(Ordering::Acquire)` and read immutable cells in `[reader_cursor .. available]`.
  - Storage uses `UnsafeCell<Box<[f32; CAPACITY]>>` encapsulated behind a safe `SharedAudioRing` API with bounds and overrun checks.

---

### 2.5 Proposed `src/audio/` Module Breakdown

```text
src/audio/
├── mod.rs
├── spsc_raw.rs        # Lock-free SPSC buffer (cpal callback -> resampler; 0 allocs in callback)
├── ring.rs            # Safe SPMC SharedAudioRing (16 kHz f32, AtomicU64 write_index + Condvar)
├── capture.rs         # CPAL Recorder writing directly into spsc_raw
├── resample.rs        # StreamingResampler draining spsc_raw into SharedAudioRing
├── kws_worker.rs      # Consumer 1: kws_cursor reader -> WakeEvent { begin_index, end_index, generation }
├── vad_endpointer.rs  # Consumer 2: vad_cursor reader from end_index -> TranscribeJob at endpoint_index
├── asr_worker.rs      # Consumer 3: SenseVoice thread -> slices [end_index..endpoint_index] -> VlcCommand
└── format.rs          # Offline WAV test helpers
```

> **Note:** Consumers 1 and 2 are lightweight (~0.02 RTF combined) and can run cooperatively in one non-blocking coordinator loop reading `512`-sample windows from `SharedAudioRing`. Consumer 3 runs SenseVoice on a dedicated worker thread so `decode()` never stalls `kws_cursor` or `vad_cursor`.

---

### 2.6 Optional Extension: Local Dual-Consumer Fast Path

Because `SharedAudioRing` supports multiple independent read cursors at near-zero cost, a local command-phrase spotter can later run alongside SenseVoice without changing the buffer layer:

- **Cursor A (Fast path — KWS command grammar):** Reads from `end_index` looking for exact one-word commands (`PAUSE`, `PLAY`, `MUTE`, `NEXT`, `PREVIOUS`) and fires immediately on the final phoneme (~0 ms silence wait).
- **Cursor B (Full path — VAD + SenseVoice):** Reads from `end_index` for parameterized phrases (`"set volume to seventy five"`, `"seek to one minute thirty"`, `"rewind fifteen seconds"`).
- **Local arbitrator (`utterance_id`):** Each wake event increments `utterance_id: u64`. If Cursor A dispatches a high-confidence one-word command for `utterance_id`, Cursor B cancels its pending `TranscribeJob` for that same `utterance_id`.

---

## 3. Current vs. Updated Architecture

| Area | Current Architecture | Updated SPMC Ring Architecture |
| :--- | :--- | :--- |
| **Audio buffering** | 5 separate heap structures (`Vec`, `crossbeam_channel`, `pending`, `input_accum`, `VecDeque`, `asr_samples`) | 1 lock-free raw SPSC queue + 1 shared `1.0 MiB` (`16.38 s`) 16 kHz `f32` SPMC ring |
| **CPAL callback allocations** | 1 `Vec<f32>` allocation per callback (~100–750 allocs/sec) | **0** allocations (writes into pre-allocated SPSC slice) |
| **Listening-state allocations** | `Vec<f32>` clone pushed/popped in `pre_buffer` every 32 ms | **0** allocations (`kws_cursor` advances by `+512` over static ring) |
| **Post-wake-word handoff** | Relative math over `kws_samples_fed` + `VecDeque` tail drain | Exact global `u64` cursor (`vad_cursor = end_index`) |
| **ASR input extraction** | Growing `asr_samples: Vec<f32>` appended every 32 ms | Single `copy_range(end_index..endpoint_index)` into reusable scratch buffer |
| **SenseVoice threading** | Blocks `AudioConsumer` thread during `decode()` | Dedicated ASR worker thread; KWS and ring producer never pause |
| **Wake-word barge-in** | Not possible (KWS disabled during `Capturing` and `decode`) | Supported (`kws_cursor` keeps scanning; new `WakeEvent` supersedes prior capture) |
| **Long-command overwrite safety** | Bounded only by channel chunks during stalls | `16.38 s` ring holds >4× `MAX_CAPTURE_DURATION` (`3.5 s`) with overrun checks |

---

## 4. Incremental Migration Plan

1. **Introduce `SharedAudioRing` (`src/audio/ring.rs`)**
   Implement the `262,144`-sample (`16.38 s`) SPMC ring buffer with `write_samples(&[f32])`, blocking `wait_for_samples(cursor, min_count)`, non-blocking `copy_range(start..end, &mut out)`, and unit tests covering wrap-around and overrun detection.

2. **Lock-free capture-to-resampler producer**
   Replace `crossbeam_channel::Sender<Vec<f32>>` in `Recorder` with a fixed-capacity lock-free SPSC sample buffer feeding `StreamingResampler` into `SharedAudioRing`.

3. **Cursor-driven KWS + VAD coordinator**
   Refactor `AudioConsumer` to read `512`-sample windows via `kws_cursor` and `vad_cursor = end_index`, removing `input_accum`, `pre_buffer`, `vad_accum`, and `asr_samples`.

4. **Dedicated SenseVoice worker thread**
   Move `OfflineRecognizer` onto an ASR worker thread consuming `TranscribeJob { utterance_id, start: end_index, end: endpoint_index }` and cancelling stale jobs on barge-in.
