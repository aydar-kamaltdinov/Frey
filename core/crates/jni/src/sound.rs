// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! The guest's sound through an AAudio output stream: the stream's own (high
//! priority) thread takes interleaved stereo PCM16 from the kernel's [`AudioOutput`]
//! whenever it needs more, and plays silence for what the guest has not produced yet. The
//! emulation never waits for it.
//!
//! Bindings to the NDK's AAudio (aaudio/AAudio.h, API 26).

use frey_system::kernel::audio::AudioOutput;
use std::ffi::c_void;
use std::sync::Arc;

#[repr(C)]
struct AAudioStreamBuilder {
    _private: [u8; 0],
}

#[repr(C)]
struct AAudioStream {
    _private: [u8; 0],
}

type DataCallback = extern "C" fn(
    stream: *mut AAudioStream,
    user_data: *mut c_void,
    audio_data: *mut c_void,
    frames: i32,
) -> i32;

const AAUDIO_OK: i32 = 0;
const AAUDIO_FORMAT_PCM_I16: i32 = 1;
const AAUDIO_PERFORMANCE_MODE_LOW_LATENCY: i32 = 12;
const AAUDIO_CALLBACK_RESULT_CONTINUE: i32 = 0;
/// What the guest plays (the render driver's rate, mixed down to stereo) and how.
const SAMPLE_RATE: i32 = 48_000;
const CHANNELS: i32 = 2;

#[link(name = "aaudio")]
extern "C" {
    fn AAudio_createStreamBuilder(builder: *mut *mut AAudioStreamBuilder) -> i32;
    fn AAudioStreamBuilder_setFormat(builder: *mut AAudioStreamBuilder, format: i32);
    fn AAudioStreamBuilder_setChannelCount(builder: *mut AAudioStreamBuilder, count: i32);
    fn AAudioStreamBuilder_setSampleRate(builder: *mut AAudioStreamBuilder, rate: i32);
    fn AAudioStreamBuilder_setPerformanceMode(builder: *mut AAudioStreamBuilder, mode: i32);
    fn AAudioStreamBuilder_setDataCallback(
        builder: *mut AAudioStreamBuilder,
        callback: DataCallback,
        user_data: *mut c_void,
    );
    fn AAudioStreamBuilder_openStream(
        builder: *mut AAudioStreamBuilder,
        stream: *mut *mut AAudioStream,
    ) -> i32;
    fn AAudioStreamBuilder_delete(builder: *mut AAudioStreamBuilder) -> i32;
    fn AAudioStream_requestStart(stream: *mut AAudioStream) -> i32;
    fn AAudioStream_requestStop(stream: *mut AAudioStream) -> i32;
    fn AAudioStream_close(stream: *mut AAudioStream) -> i32;
}

extern "C" fn fill(
    _stream: *mut AAudioStream,
    user_data: *mut c_void,
    audio_data: *mut c_void,
    frames: i32,
) -> i32 {
    // SAFETY: user_data is the AudioOutput the Sound keeps alive until the stream is closed;
    // audio_data holds `frames` frames of the stream's format (two i16 each)
    unsafe {
        let host = &*(user_data as *const AudioOutput);
        let samples = (frames.max(0) * CHANNELS) as usize;
        let out = std::slice::from_raw_parts_mut(audio_data.cast::<i16>(), samples);
        host.pull(out);
    }
    AAUDIO_CALLBACK_RESULT_CONTINUE
}

/// A playing output stream; stopped and closed when dropped.
pub struct Sound {
    stream: *mut AAudioStream,
    host: Arc<AudioOutput>,
}

// SAFETY: the stream handle is used from the owning thread only (start, then stop/close on
// drop); AAudio runs the callback on its own thread with the shared AudioOutput
unsafe impl Send for Sound {}

impl Sound {
    /// Opens and starts a stream playing what the guest sends to `host`; None if the device
    /// has no output.
    pub fn start(host: Arc<AudioOutput>) -> Option<Self> {
        // SAFETY: AAudio calls with valid out-pointers; the builder is deleted on every path
        unsafe {
            let mut builder = std::ptr::null_mut();
            if AAudio_createStreamBuilder(&mut builder) != AAUDIO_OK {
                return None;
            }
            AAudioStreamBuilder_setFormat(builder, AAUDIO_FORMAT_PCM_I16);
            AAudioStreamBuilder_setChannelCount(builder, CHANNELS);
            AAudioStreamBuilder_setSampleRate(builder, SAMPLE_RATE);
            AAudioStreamBuilder_setPerformanceMode(builder, AAUDIO_PERFORMANCE_MODE_LOW_LATENCY);
            AAudioStreamBuilder_setDataCallback(builder, fill, Arc::as_ptr(&host) as *mut c_void);
            let mut stream = std::ptr::null_mut();
            let opened = AAudioStreamBuilder_openStream(builder, &mut stream);
            AAudioStreamBuilder_delete(builder);
            if opened != AAUDIO_OK || stream.is_null() {
                return None;
            }
            host.set_wanted(true);
            if AAudioStream_requestStart(stream) != AAUDIO_OK {
                host.set_wanted(false);
                AAudioStream_close(stream);
                return None;
            }
            Some(Self { stream, host })
        }
    }
}

impl Drop for Sound {
    fn drop(&mut self) {
        self.host.set_wanted(false);
        // SAFETY: the stream opened in start; after close the callback no longer runs, so
        // the AudioOutput may go
        unsafe {
            AAudioStream_requestStop(self.stream);
            AAudioStream_close(self.stream);
        }
    }
}
