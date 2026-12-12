use std::{
    cell::UnsafeCell,
    sync::{Condvar, Mutex, atomic::AtomicU64},
};

pub const CAPACITY: usize = 262_144; // 2^18 f32 samples (1 MiB, ~16.38 s at 16 kHz)

pub struct SharedAudioRing {
    ring_buffer: Box<[UnsafeCell<f32>; CAPACITY]>,
    write_index: AtomicU64,
    closed: Mutex<bool>,
    //NOTE
    condvar: Condvar,
}

// SAFETY: Only a single producer writes into `ring_buffer` before publishing
// `write_index` with `Ordering::Release`, and readers load `write_index` with
// `Ordering::Acquire` and verify no overrun occurred before/after copying slots.
unsafe impl Sync for SharedAudioRing {}

impl SharedAudioRing {
    pub fn new() -> Self {
        //NOTE
        let ring_buffer: Box<[UnsafeCell<f32>; CAPACITY]> =
            std::iter::repeat_with(|| UnsafeCell::new(0.0_f32))
                .take(CAPACITY)
                .collect::<Vec<_>>()
                .into_boxed_slice()
                .try_into()
                .ok()
                .expect("ring buffer length matches CAPACITY");

        Self {
            ring_buffer,
            write_index: AtomicU64::new(0),
            closed: Mutex::new(false),
            condvar: Condvar::new(),
        }
    }
}

impl Default for SharedAudioRing {
    fn default() -> Self {
        Self::new()
    }
}
