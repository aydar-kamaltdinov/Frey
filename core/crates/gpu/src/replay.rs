// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Recording what the renderer is given, to replay it without the rest of the console
//! (`frey-replay`): rendering fixes are then checked in seconds on a fixed frame instead of
//! running the game to the scene each time.
//!
//! [`RecordingRenderer`] wraps the real renderer. After `start` (real time) it waits for a frame
//! end, then writes: physical memory (non-zero pages) and the whole register file, and for
//! every renderer call the registers changed since the previous call, the memory the call read
//! whose bytes changed since recorded, the complete gamma LUT when it changes, and the call
//! itself. After `frames` frame ends the file
//! is finished and calls only pass through; with a trigger file (`when_file`) the next time it
//! appears begins the next recording, numbered (`numbered_path`); the same goes for each request
//! (`when_requested`, the app's "Record frames" button).
//!
//! [`Replay`] reads a recording back: [`Replay::next`] applies registers and memory to its own
//! [`ReplayBus`] and returns the call to make on a fresh renderer.
//!
//! File: "FREYREC3" (also reads "FREYREC1" and "FREYREC2"), then an lz4 frame of events (little-endian): tag u8 —
//! 1 memory (address u32, length u32, bytes), 2 registers (count u32, then index u32 + value u32
//! each), 3 draw (opcode u8, initiator u32, then payload, vertex shader, pixel shader as count
//! u32 + words), 4 frame end (front buffer u32), 5 sample-count event (address u32),
//! 6 gamma snapshot (GAMMA_SNAPSHOT_WORDS u32 words, including its version),
//! 7 synchronous materialization (address u32), 8 asynchronous CPU read request
//! (address u32), 9 renderer idle. Version 3 adds 10 VIZ_QUERY (word u32) and 11 draw with
//! visibility (word u32 followed by tag 3 body). Version 1 omitted tags 7–9 and did not
//! track GPU ownership. Replaying it keeps that behavior.

use crate::fast_hash::FastMap as HashMap;
use std::io::{Read, Write};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::bus::GpuBus;
use crate::display::{GammaLut, GAMMA_SNAPSHOT_WORDS};
use crate::registers::{Registers, REGISTER_COUNT};
use crate::renderer::{Draw, FrameInfo, Renderer, RendererWork};

const LEGACY: &[u8; 8] = b"FREYREC1";
const VERSION_2: &[u8; 8] = b"FREYREC2";
const MAGIC: &[u8; 8] = b"FREYREC3";
/// Debugging: env FREY_REPLAY_LOG_MEMORY set
fn log_memory() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("FREY_REPLAY_LOG_MEMORY").is_some())
}

/// Physical memory the console has (512 MB)
const PHYSICAL_SIZE: usize = 512 << 20;
const PAGE: usize = 4096;

const TAG_MEMORY: u8 = 1;
const TAG_REGISTERS: u8 = 2;
const TAG_DRAW: u8 = 3;
const TAG_FRAME_END: u8 = 4;
/// ZPASS_DONE (occlusion counts): replayed so the renderer counts the same queries
const TAG_SAMPLE_COUNT: u8 = 5;
/// Complete indexed LUT state: port values alone lose every write except the last one.
const TAG_GAMMA: u8 = 6;
const TAG_MATERIALIZE: u8 = 7;
const TAG_REQUEST: u8 = 8;
const TAG_IDLE: u8 = 9;
const TAG_VIZ_QUERY: u8 = 10;
const TAG_DRAW_VIZ: u8 = 11;

type Encoder = lz4_flex::frame::FrameEncoder<std::io::BufWriter<std::fs::File>>;

/// The recorder's state while a recording is open
struct Recording {
    out: Encoder,
    /// Memory as last written to the file (to write only changes)
    memory: Vec<u8>,
    borrowed: Vec<u8>,
    registers: Vec<u32>,
    gamma_revision: Option<u64>,
    frames_left: u32,
}

pub struct RecordingRenderer {
    inner: Box<dyn Renderer>,
    path: String,
    start: Instant,
    after: Duration,
    /// Frames to let pass first instead of `after` (0: by time)
    after_frames: u64,
    /// Begins at the first frame end after this file appears instead (`when_file`)
    trigger: Option<std::path::PathBuf>,
    frames_seen: u64,
    frames: u32,
    recording: Option<Recording>,
    finished: bool,
    /// Recordings begun (with a trigger file each appearance of it begins one)
    recordings: u32,
    /// Set from another thread to a frame count (the app's "Record frames" button): begins a
    /// recording of that many frames at the next frame end and is cleared to 0 then
    request: Option<Arc<AtomicU32>>,
    /// Whether the time, frame count or trigger file begins recordings; false for a recorder
    /// that records only on `request`
    automatic: bool,
}

/// The file of recording `number` (counted from 1): `path` itself for the first, then
/// `<stem>-<number>.<extension>` beside it (s1.rec, s1-2.rec, s1-3.rec...)
fn numbered_path(path: &str, number: u32) -> String {
    if number <= 1 {
        return path.to_string();
    }
    let file = std::path::Path::new(path);
    match (file.file_stem(), file.extension()) {
        (Some(stem), Some(extension)) => file
            .with_file_name(format!(
                "{}-{number}.{}",
                stem.to_string_lossy(),
                extension.to_string_lossy()
            ))
            .to_string_lossy()
            .into_owned(),
        _ => format!("{path}-{number}"),
    }
}

/// Condition that starts a [`RecordingRenderer`] capture.
#[derive(Debug, Clone, PartialEq)]
pub enum RecordingTrigger {
    /// Begins at the first frame end after this elapsed duration.
    Seconds(f64),
    /// Begins at the first frame end after this many presented frames.
    Frames(u64),
    /// Begins at the first frame end after this trigger file appears (and removes it).
    File(String),
}

/// Parsed `FREY_RECORD=<file>,<seconds | f<frame> | file:<trigger>>[,<frames>]` specification.
#[derive(Debug, Clone, PartialEq)]
pub struct RecordingSpec {
    pub path: String,
    pub trigger: RecordingTrigger,
    pub frames: u32,
}

impl RecordingSpec {
    pub fn parse(spec: &str) -> Option<Self> {
        let mut parts = spec.split(',');
        let path = parts.next()?.to_string();
        if path.is_empty() {
            return None;
        }
        let when = parts.next()?;
        let trigger = if let Some(trigger) = when.strip_prefix("file:") {
            if trigger.is_empty() {
                return None;
            }
            // A relative trigger lies next to the recording (Android properties hold 92 bytes).
            let resolved = std::path::Path::new(&path)
                .parent()
                .filter(|parent| !parent.as_os_str().is_empty() && !trigger.starts_with('/'))
                .map_or_else(
                    || std::path::PathBuf::from(trigger),
                    |folder| folder.join(trigger),
                );
            RecordingTrigger::File(resolved.to_string_lossy().into_owned())
        } else if let Some(frame) = when.strip_prefix('f') {
            RecordingTrigger::Frames(frame.parse().ok()?)
        } else {
            let seconds: f64 = when.parse().ok()?;
            if !seconds.is_finite() || seconds < 0.0 {
                return None;
            }
            RecordingTrigger::Seconds(seconds)
        };
        let frames = match parts.next() {
            Some(count) => count.parse().ok()?,
            None => 1,
        };
        if parts.next().is_some() {
            return None;
        }
        Some(Self {
            path,
            trigger,
            frames,
        })
    }

    pub fn from_env() -> Option<Self> {
        std::env::var("FREY_RECORD")
            .ok()
            .and_then(|spec| Self::parse(&spec))
    }
}

impl RecordingRenderer {
    /// Begins at the first frame end after `frames` frames instead of after a time.
    pub fn after_frames(mut self, frames: u64) -> Self {
        self.after_frames = frames;
        self
    }

    /// Begins at the first frame end after `path` exists (the player reached the scene and
    /// the file was made, `adb shell touch`), instead of after a time; the file is removed,
    /// and its next appearance begins the next recording
    pub fn when_file(mut self, path: &str) -> Self {
        self.trigger = Some(path.into());
        self
    }

    /// Also begins a recording of `request` frames at the first frame end after it is set to a
    /// non-zero count (and clears it); each request begins one more
    pub fn when_requested(mut self, request: Arc<AtomicU32>) -> Self {
        self.request = Some(request);
        self
    }

    /// Records into `path` only when `request` is set to a frame count, never on its own
    pub fn on_request(inner: Box<dyn Renderer>, path: &str, request: Arc<AtomicU32>) -> Self {
        let mut recorder = Self::new(inner, path, Duration::ZERO, 1).when_requested(request);
        recorder.automatic = false;
        recorder
    }

    /// Builds a recorder from a parsed [`RecordingSpec`].
    pub fn from_spec(inner: Box<dyn Renderer>, spec: RecordingSpec) -> Self {
        let after = match spec.trigger {
            RecordingTrigger::Seconds(seconds) => Duration::from_secs_f64(seconds),
            _ => Duration::ZERO,
        };
        let recorder = Self::new(inner, &spec.path, after, spec.frames);
        match spec.trigger {
            RecordingTrigger::File(trigger) => recorder.when_file(&trigger),
            RecordingTrigger::Frames(frames) => recorder.after_frames(frames),
            RecordingTrigger::Seconds(_) => recorder,
        }
    }

    /// Records `frames` frames into `path`, beginning at the first frame end `after` from now.
    pub fn new(inner: Box<dyn Renderer>, path: &str, after: Duration, frames: u32) -> Self {
        Self {
            inner,
            path: path.to_string(),
            start: Instant::now(),
            after,
            after_frames: 0,
            trigger: None,
            frames_seen: 0,
            frames: frames.max(1),
            recording: None,
            finished: false,
            recordings: 0,
            request: None,
            automatic: true,
        }
    }

    /// Whether the next recording begins at this frame end. A trigger file is taken away
    /// when seen; one that cannot be removed ends the recordings (it would begin one at every
    /// frame end)
    fn due(&mut self) -> bool {
        if let Some(request) = &self.request {
            let frames = request.swap(0, Ordering::Relaxed);
            if frames > 0 {
                self.frames = frames;
                return true;
            }
        }
        if !self.automatic {
            return false;
        }
        match &self.trigger {
            Some(file) if file.exists() => match std::fs::remove_file(file) {
                Ok(()) => true,
                Err(error) => {
                    println!(
                        "recording trigger {} not removed ({error}): no more recordings",
                        file.display()
                    );
                    self.finished = true;
                    false
                }
            },
            Some(_) => false,
            None if self.after_frames > 0 => self.frames_seen >= self.after_frames,
            None => self.start.elapsed() >= self.after,
        }
    }

    /// The file the current (or last) recording goes to
    fn current_path(&self) -> String {
        numbered_path(&self.path, self.recordings)
    }

    fn begin(&mut self, bus: &mut dyn GpuBus) -> std::io::Result<()> {
        self.recordings += 1;
        let file = std::fs::File::create(self.current_path())?;
        let mut writer = std::io::BufWriter::new(file);
        writer.write_all(MAGIC)?;
        let mut recording = Recording {
            out: lz4_flex::frame::FrameEncoder::new(writer),
            memory: vec![0; PHYSICAL_SIZE],
            borrowed: Vec::new(),
            registers: vec![0; REGISTER_COUNT],
            gamma_revision: None,
            frames_left: self.frames,
        };
        for page in (0..PHYSICAL_SIZE).step_by(PAGE) {
            let slot = &mut recording.memory[page..page + PAGE];
            bus.read_bytes(page as u32, slot);
            if slot.iter().any(|&byte| byte != 0) {
                let bytes = slot.to_vec();
                write_memory(&mut recording.out, page as u32, &bytes)?;
            }
        }
        recording.write_registers(bus.registers())?;
        self.recording = Some(recording);
        println!("recording to {}", self.current_path());
        Ok(())
    }

    fn end(&mut self) {
        if let Some(recording) = self.recording.take() {
            let finished = recording.out.finish().map_err(std::io::Error::other);
            match finished.and_then(|mut writer| writer.flush()) {
                Ok(()) => println!("recording finished: {}", self.current_path()),
                Err(error) => println!("recording failed: {error}"),
            }
        }
        // A trigger file begins one recording each time it appears (it was removed when seen),
        // and so does each request
        self.finished = self.trigger.is_none() && self.request.is_none();
    }
}

impl Recording {
    fn write_registers(&mut self, registers: &Registers) -> std::io::Result<()> {
        let mut changed = Vec::new();
        for (index, old) in self.registers.iter_mut().enumerate() {
            let value = registers.get(index as u32);
            if value != *old {
                *old = value;
                changed.push((index as u32, value));
            }
        }
        if !changed.is_empty() {
            self.out.write_all(&[TAG_REGISTERS])?;
            self.out.write_all(&(changed.len() as u32).to_le_bytes())?;
            for (index, value) in changed {
                self.out.write_all(&index.to_le_bytes())?;
                self.out.write_all(&value.to_le_bytes())?;
            }
        }
        // Snapshot every port-state revision, even when the ramp generation and last port
        // values stay the same (RW_INDEX resets the PWL channel). Sorted raw deltas can also
        // reorder an ignored data write after a mode switch, so the full state corrects it.
        if self.gamma_revision != Some(registers.gamma_revision()) {
            let gamma = registers.gamma();
            self.out.write_all(&[TAG_GAMMA])?;
            for word in gamma.snapshot() {
                self.out.write_all(&word.to_le_bytes())?;
            }
            self.gamma_revision = Some(gamma.revision());
        }
        Ok(())
    }
}

fn write_memory(out: &mut Encoder, address: u32, bytes: &[u8]) -> std::io::Result<()> {
    out.write_all(&[TAG_MEMORY])?;
    out.write_all(&address.to_le_bytes())?;
    out.write_all(&(bytes.len() as u32).to_le_bytes())?;
    out.write_all(bytes)
}

fn write_words(out: &mut Encoder, words: &[u32]) -> std::io::Result<()> {
    out.write_all(&(words.len() as u32).to_le_bytes())?;
    for word in words {
        out.write_all(&word.to_le_bytes())?;
    }
    Ok(())
}

/// The real bus, noting reads whose bytes differ from what the recording holds
struct RecordingBus<'a> {
    inner: &'a mut dyn GpuBus,
    memory: &'a mut [u8],
    borrowed: &'a mut Vec<u8>,
    /// Changed ranges read during the call, written before it
    reads: Vec<(u32, Vec<u8>)>,
}

impl RecordingBus<'_> {
    fn note(memory: &mut [u8], reads: &mut Vec<(u32, Vec<u8>)>, physical: u32, bytes: &[u8]) {
        let start = physical as usize;
        let Some(slot) = memory.get_mut(start..start + bytes.len()) else {
            return;
        };
        if slot != bytes {
            slot.copy_from_slice(bytes);
            reads.push((physical, bytes.to_vec()));
        }
    }
}

impl GpuBus for RecordingBus<'_> {
    fn read_physical(&mut self, physical: u32) -> u32 {
        let value = self.inner.read_physical(physical);
        Self::note(self.memory, &mut self.reads, physical, &value.to_be_bytes());
        value
    }

    fn write_physical(&mut self, physical: u32, value: u32) {
        self.inner.write_physical(physical, value);
    }

    fn write_fence(&mut self, physical: u32, value: u32) {
        self.inner.write_fence(physical, value);
    }

    fn registers(&mut self) -> &mut Registers {
        self.inner.registers()
    }

    fn read_bytes(&mut self, physical: u32, out: &mut [u8]) {
        self.inner.read_bytes(physical, out);
        Self::note(self.memory, &mut self.reads, physical, out);
    }

    fn read_physical_bytes(&mut self, physical: u32, length: usize) -> Option<&[u8]> {
        let source = self.inner.read_physical_bytes(physical, length)?;
        // Snapshot once so guest writes during the draw cannot make the recorded bytes differ
        // from the bytes the renderer gets.
        self.borrowed.clear();
        self.borrowed.extend_from_slice(source);
        Self::note(self.memory, &mut self.reads, physical, self.borrowed);
        Some(self.borrowed)
    }

    fn watch(&mut self, physical: u32, length: u32) {
        self.inner.watch(physical, length);
    }

    fn watch_versioned(
        &mut self,
        holds: crate::bus::Watched,
        physical: u32,
        length: u32,
    ) -> Option<u32> {
        self.inner.watch_versioned(holds, physical, length)
    }

    fn watch_for_textures(&mut self, physical: u32, length: u32) {
        self.inner.watch_for_textures(physical, length);
    }

    fn protect_gpu_read(&mut self, physical: u32, length: u32) -> Vec<(u32, u32)> {
        self.inner.protect_gpu_read(physical, length)
    }

    fn unprotect_gpu_read(&mut self, physical: u32, length: u32) {
        self.inner.unprotect_gpu_read(physical, length);
    }

    fn has_gpu_read(&self, physical: u32, length: u32) -> bool {
        self.inner.has_gpu_read(physical, length)
    }

    fn claim_gpu_writeback(&self, physical: u32, length: u32) -> bool {
        self.inner.claim_gpu_writeback(physical, length)
    }

    fn can_store_resolve(&self, physical: u32, length: u32) -> bool {
        self.inner.can_store_resolve(physical, length)
    }

    fn gpu_store_done(&mut self, physical: u32, length: u32, textures: bool) {
        self.inner.gpu_store_done(physical, length, textures);
    }

    fn texture_epoch(&self) -> Option<u64> {
        self.inner.texture_epoch()
    }

    fn take_dirty(&mut self, physical: u32, length: u32) -> bool {
        self.inner.take_dirty(physical, length)
    }

    fn gpu_epoch(&self) -> Option<u64> {
        self.inner.gpu_epoch()
    }

    fn tracked_range_version(&self, physical: u32, length: u32) -> Option<u32> {
        self.inner.tracked_range_version(physical, length)
    }

    fn range_version(&self, physical: u32, length: u32) -> Option<u32> {
        self.inner.range_version(physical, length)
    }

    fn write_bytes(&mut self, physical: u32, data: &[u8]) {
        self.inner.write_bytes(physical, data);
    }

    fn materialize_gpu_bytes(&mut self, physical: u32, data: &[u8]) {
        self.inner.materialize_gpu_bytes(physical, data);
    }
}

impl RecordingRenderer {
    /// Runs `call` on the inner renderer through a recording bus; the changed reads go to the
    /// file before `event` (the call itself).
    fn recorded<T>(
        &mut self,
        bus: &mut dyn GpuBus,
        call: impl FnOnce(&mut dyn Renderer, &mut dyn GpuBus) -> T,
        event: impl FnOnce(&mut Encoder) -> std::io::Result<()>,
    ) -> T {
        let Some(recording) = self.recording.as_mut() else {
            return call(self.inner.as_mut(), bus);
        };
        let mut io = recording.write_registers(bus.registers());
        let mut recorder = RecordingBus {
            inner: bus,
            memory: &mut recording.memory,
            borrowed: &mut recording.borrowed,
            reads: Vec::new(),
        };
        let result = call(self.inner.as_mut(), &mut recorder);
        for (address, bytes) in std::mem::take(&mut recorder.reads) {
            io = io.and_then(|()| write_memory(&mut recording.out, address, &bytes));
        }
        io = io.and_then(|()| event(&mut recording.out));
        if let Err(error) = io {
            println!("recording failed: {error}");
            self.recording = None;
            self.finished = true;
        }
        result
    }

    fn record_draw(
        &mut self,
        bus: &mut dyn GpuBus,
        draw: &Draw,
        viz: Option<u32>,
    ) -> Result<(), String> {
        self.recorded(
            bus,
            |renderer, bus| match viz {
                Some(word) => renderer.draw_viz(bus, draw, word),
                None => renderer.draw(bus, draw),
            },
            |out| {
                if let Some(word) = viz {
                    out.write_all(&[TAG_DRAW_VIZ])?;
                    out.write_all(&word.to_le_bytes())?;
                } else {
                    out.write_all(&[TAG_DRAW])?;
                }
                out.write_all(&[draw.opcode])?;
                out.write_all(&draw.initiator.to_le_bytes())?;
                write_words(out, draw.payload)?;
                write_words(out, draw.vertex_shader)?;
                write_words(out, draw.pixel_shader)
            },
        )
    }

    fn record_event(&mut self, bytes: &[u8]) {
        if let Some(recording) = &mut self.recording {
            if let Err(error) = recording.out.write_all(bytes) {
                println!("recording failed: {error}");
                self.recording = None;
                self.finished = true;
            }
        }
    }
}

impl Renderer for RecordingRenderer {
    fn on_failure(&mut self, handler: crate::renderer::FailureHandler) {
        self.inner.on_failure(handler);
    }

    fn draw(&mut self, bus: &mut dyn GpuBus, draw: &Draw) -> Result<(), String> {
        self.record_draw(bus, draw, None)
    }

    fn draw_viz(&mut self, bus: &mut dyn GpuBus, draw: &Draw, word: u32) -> Result<(), String> {
        self.record_draw(bus, draw, Some(word))
    }

    fn viz_query(&mut self, word: u32) {
        let [a, b, c, d] = word.to_le_bytes();
        self.record_event(&[TAG_VIZ_QUERY, a, b, c, d]);
        self.inner.viz_query(word)
    }

    // Not recorded: a replay without them checks memory at every use.
    fn caches_invalidated(&mut self, physical: u32, bytes: u32) {
        self.inner.caches_invalidated(physical, bytes);
    }

    fn texture_cache_invalidated(&mut self) {
        self.inner.texture_cache_invalidated();
    }

    fn forget_texture_flushes(&mut self) {
        self.inner.forget_texture_flushes();
    }

    fn idle(&mut self, bus: &mut dyn GpuBus) {
        // Idle polls do not consume draw state. Avoid scanning the register file.
        self.record_event(&[TAG_IDLE]);
        self.inner.idle(bus)
    }

    fn results_pending(&self) -> bool {
        self.inner.results_pending()
    }

    fn arm_result_wake(&mut self) -> bool {
        self.inner.arm_result_wake()
    }

    fn work_recorded(&self) -> u64 {
        self.inner.work_recorded()
    }

    fn exports_recorded(&self) -> u64 {
        self.inner.exports_recorded()
    }

    fn complete_work(&mut self, bus: &mut dyn GpuBus) -> u64 {
        self.inner.complete_work(bus)
    }

    fn submit_work(&mut self, ticket: u64, now: bool) {
        self.inner.submit_work(ticket, now)
    }

    fn finish_work(&mut self, ticket: u64) {
        self.inner.finish_work(ticket)
    }

    fn captures_extents(&self) -> bool {
        self.inner.captures_extents()
    }

    fn capture_extents_of_next_draw(&mut self) {
        self.inner.capture_extents_of_next_draw()
    }

    fn extents_event(&mut self, bus: &mut dyn GpuBus, address: u32) {
        self.inner.extents_event(bus, address)
    }

    fn write_extents(&mut self, bus: &mut dyn GpuBus) {
        self.inner.write_extents(bus)
    }

    fn materialize_gpu_read(&mut self, bus: &mut dyn GpuBus, physical: u32) {
        self.recorded(
            bus,
            |renderer, bus| renderer.materialize_gpu_read(bus, physical),
            |out| {
                out.write_all(&[TAG_MATERIALIZE])?;
                out.write_all(&physical.to_le_bytes())
            },
        )
    }

    fn request_gpu_read(&mut self, bus: &mut dyn GpuBus, physical: u32) {
        self.recorded(
            bus,
            |renderer, bus| renderer.request_gpu_read(bus, physical),
            |out| {
                out.write_all(&[TAG_REQUEST])?;
                out.write_all(&physical.to_le_bytes())
            },
        )
    }

    fn sample_count(&mut self, bus: &mut dyn GpuBus, address: u32) -> bool {
        self.recorded(
            bus,
            |renderer, bus| renderer.sample_count(bus, address),
            |out| {
                out.write_all(&[TAG_SAMPLE_COUNT])?;
                out.write_all(&address.to_le_bytes())
            },
        )
    }

    fn sample_ticket(&self) -> u64 {
        self.inner.sample_ticket()
    }

    fn frame_end(&mut self, bus: &mut dyn GpuBus, front_buffer: u32) {
        self.frames_seen += 1;
        self.recorded(
            bus,
            |renderer, bus| renderer.frame_end(bus, front_buffer),
            |out| {
                out.write_all(&[TAG_FRAME_END])?;
                out.write_all(&front_buffer.to_le_bytes())
            },
        );
        if let Some(recording) = self.recording.as_mut() {
            recording.frames_left -= 1;
            if recording.frames_left == 0 {
                self.end();
            }
        } else if !self.finished && self.due() {
            println!(
                "recording {} frames into {} from frame {}",
                self.frames,
                numbered_path(&self.path, self.recordings + 1),
                self.frames_seen
            );
            if let Err(error) = self.begin(bus) {
                println!("recording failed: {error}");
                self.finished = true;
            }
        }
    }

    fn finish(&mut self) {
        self.inner.finish();
    }

    fn latest_frame(&mut self) -> Option<(u32, u32, Vec<u8>)> {
        self.inner.latest_frame()
    }

    fn latest_frame_after(&mut self, after: Option<u64>, rgba: &mut Vec<u8>) -> Option<FrameInfo> {
        self.inner.latest_frame_after(after, rgba)
    }

    fn capture(&mut self, address: u32) -> Option<(u32, u32, Vec<u8>)> {
        self.inner.capture(address)
    }

    fn resolved_images(&mut self) -> Vec<(u32, u32, u32, Vec<u8>)> {
        self.inner.resolved_images()
    }

    fn log_lines(&self) -> Vec<String> {
        self.inner.log_lines()
    }

    fn completed_work(&self) -> Option<RendererWork> {
        self.inner.completed_work()
    }

    fn report(&self) -> String {
        self.inner.report()
    }
}

impl Drop for RecordingRenderer {
    fn drop(&mut self) {
        self.end();
    }
}

/// Memory and registers of a replay. Memory is kept in pages; `take_dirty` reports a range as
/// written when a page in it changed since that range was last asked about.
#[derive(Default)]
pub struct ReplayBus {
    pages: HashMap<u32, Box<[u8; PAGE]>>,
    /// Change number of each physical page (unwritten pages are 0). Allocated on the first
    /// memory event: range checks scan adjacent words rather than hashing every page. The
    /// fixed 512 MiB address space bounds this table to 1 MiB, independently of the input.
    page_epochs: Vec<u64>,
    /// Ownership flag per 4 KiB page. Empty for legacy recordings.
    gpu_owned: Vec<bool>,
    epoch: u64,
    /// Pages watched for textures and the count writes to them change (`texture_epoch`)
    texture_pages: Vec<bool>,
    texture_epoch: u64,
    asked: HashMap<(u32, u32), u64>,
    registers: Registers,
}

impl ReplayBus {
    /// Replay recordings that distinguish GPU-resident pages from guest RAM.
    pub fn with_gpu_ownership() -> Self {
        Self {
            gpu_owned: vec![false; PHYSICAL_SIZE / PAGE],
            ..Self::default()
        }
    }

    fn page(&mut self, number: u32) -> &mut [u8; PAGE] {
        self.pages
            .entry(number)
            .or_insert_with(|| Box::new([0; PAGE]))
    }

    fn store(&mut self, physical: u32, data: &[u8]) {
        self.epoch += 1;
        let mut address = physical as usize;
        let mut rest = data;
        while !rest.is_empty() && address < PHYSICAL_SIZE {
            let (number, offset) = ((address / PAGE) as u32, address % PAGE);
            let length = rest.len().min(PAGE - offset);
            self.page(number)[offset..offset + length].copy_from_slice(&rest[..length]);
            if self.page_epochs.is_empty() {
                self.page_epochs.resize(PHYSICAL_SIZE / PAGE, 0);
            }
            self.page_epochs[number as usize] = self.epoch;
            if self
                .texture_pages
                .get(number as usize)
                .copied()
                .unwrap_or(false)
            {
                self.texture_epoch += 1;
            }
            (address, rest) = (address + length, &rest[length..]);
        }
    }

    /// Intersect with RAM before narrowing so an address plus size cannot wrap.
    fn page_range(physical: u32, length: u32, limit: usize) -> std::ops::Range<usize> {
        let start = (physical as usize / PAGE).min(limit);
        if length == 0 {
            return start..start;
        }
        let end = (u64::from(physical) + u64::from(length)).div_ceil(PAGE as u64);
        start..end.min(limit as u64) as usize
    }

    fn epochs(&self, physical: u32, length: u32) -> &[u64] {
        &self.page_epochs[Self::page_range(physical, length.max(1), self.page_epochs.len())]
    }

    /// Measuring: all of physical memory as it is now (512 MiB)
    pub fn memory_copy(&self) -> Vec<u8> {
        let mut copy = vec![0u8; PHYSICAL_SIZE];
        for (&number, page) in &self.pages {
            let start = number as usize * PAGE;
            if let Some(slot) = copy.get_mut(start..start + PAGE) {
                slot.copy_from_slice(&page[..]);
            }
        }
        copy
    }

    fn load(&self, physical: u32, out: &mut [u8]) {
        let mut address = physical as usize;
        let mut rest = out;
        while !rest.is_empty() {
            let (number, offset) = ((address / PAGE) as u32, address % PAGE);
            let length = rest.len().min(PAGE - offset);
            let (chunk, tail) = rest.split_at_mut(length);
            match self.pages.get(&number) {
                Some(page) => chunk.copy_from_slice(&page[offset..offset + length]),
                None => chunk.fill(0),
            }
            (address, rest) = (address + length, tail);
        }
    }
}

impl GpuBus for ReplayBus {
    fn protect_gpu_read(&mut self, physical: u32, length: u32) -> Vec<(u32, u32)> {
        let pages = Self::page_range(physical, length, self.gpu_owned.len());
        self.gpu_owned[pages].fill(true);
        Vec::new()
    }

    fn unprotect_gpu_read(&mut self, physical: u32, length: u32) {
        let pages = Self::page_range(physical, length, self.gpu_owned.len());
        self.gpu_owned[pages].fill(false);
    }

    fn has_gpu_read(&self, physical: u32, length: u32) -> bool {
        self.gpu_owned[Self::page_range(physical, length, self.gpu_owned.len())].contains(&true)
    }

    fn read_physical(&mut self, physical: u32) -> u32 {
        let mut word = [0u8; 4];
        self.load(physical, &mut word);
        u32::from_be_bytes(word)
    }

    fn write_physical(&mut self, physical: u32, value: u32) {
        self.store(physical, &value.to_be_bytes());
    }

    fn registers(&mut self) -> &mut Registers {
        &mut self.registers
    }

    fn shared_registers(&self) -> Option<&Registers> {
        Some(&self.registers)
    }

    fn read_bytes(&mut self, physical: u32, out: &mut [u8]) {
        self.load(physical, out);
    }

    fn take_dirty(&mut self, physical: u32, length: u32) -> bool {
        let newest = self
            .epochs(physical, length)
            .iter()
            .copied()
            .max()
            .unwrap_or(0);
        let asked = self
            .asked
            .insert((physical, length), self.epoch)
            .unwrap_or(0);
        newest > asked || asked == 0
    }

    fn write_bytes(&mut self, physical: u32, data: &[u8]) {
        self.store(physical, data);
    }

    /// Every memory event changes it
    fn gpu_epoch(&self) -> Option<u64> {
        Some(self.epoch)
    }

    fn watch_for_textures(&mut self, physical: u32, length: u32) {
        if self.texture_pages.is_empty() {
            self.texture_pages.resize(PHYSICAL_SIZE / PAGE, false);
        }
        let first = (physical as usize / PAGE).min(self.texture_pages.len());
        let end = ((u64::from(physical) + u64::from(length.max(1)) - 1) / PAGE as u64 + 1)
            .min(self.texture_pages.len() as u64) as usize;
        self.texture_pages[first..end].fill(true);
    }

    /// Memory events on pages watched for textures change it
    fn texture_epoch(&self) -> Option<u64> {
        Some(self.texture_epoch)
    }

    fn tracked_range_version(&self, physical: u32, length: u32) -> Option<u32> {
        if self.has_gpu_read(physical, length) {
            return None;
        }
        self.range_version(physical, length)
    }

    /// The pages' change numbers summed: changes when any of them was written
    fn range_version(&self, physical: u32, length: u32) -> Option<u32> {
        Some(
            self.epochs(physical, length)
                .iter()
                .map(|&epoch| epoch as u32)
                .fold(0u32, u32::wrapping_add),
        )
    }
}

/// A renderer call read back from a recording
pub enum Call {
    VizQuery(u32),
    Idle,
    GpuRead {
        physical: u32,
        wait: bool,
    },
    Draw {
        viz: Option<u32>,
        opcode: u8,
        initiator: u32,
        payload: Vec<u32>,
        vertex_shader: Vec<u32>,
        pixel_shader: Vec<u32>,
    },
    FrameEnd {
        front_buffer: u32,
    },
    /// ZPASS_DONE: the samples counted so far to `address`
    SampleCount {
        address: u32,
    },
}

pub struct Replay {
    input: lz4_flex::frame::FrameDecoder<std::io::BufReader<std::fs::File>>,
    pub bus: ReplayBus,
    supports_viz: bool,
    gamma_snapshot_seen: bool,
    gamma_warning_shown: bool,
}

impl Replay {
    pub fn open(path: &str) -> std::io::Result<Self> {
        let mut reader = std::io::BufReader::new(std::fs::File::open(path)?);
        let mut magic = [0u8; 8];
        reader.read_exact(&mut magic)?;
        let bus = match &magic {
            MAGIC | VERSION_2 => ReplayBus::with_gpu_ownership(),
            LEGACY => ReplayBus::default(),
            _ => return Err(std::io::Error::other("not a Frey recording")),
        };
        Ok(Self {
            input: lz4_flex::frame::FrameDecoder::new(reader),
            bus,
            supports_viz: &magic == MAGIC,
            gamma_snapshot_seen: false,
            gamma_warning_shown: false,
        })
    }

    fn u32(&mut self) -> std::io::Result<u32> {
        let mut bytes = [0u8; 4];
        self.input.read_exact(&mut bytes)?;
        Ok(u32::from_le_bytes(bytes))
    }

    fn words(&mut self) -> std::io::Result<Vec<u32>> {
        let count = self.u32()?;
        (0..count).map(|_| self.u32()).collect()
    }

    fn warn_legacy_gamma(&mut self) {
        if !self.gamma_snapshot_seen && !self.gamma_warning_shown {
            eprintln!("warning: recording has no complete gamma-LUT snapshot; replay scanout colours may differ from the live run");
            self.gamma_warning_shown = true;
        }
    }

    /// Applies memory and register events up to the next call and returns it; None at the end.
    pub fn next(&mut self) -> std::io::Result<Option<Call>> {
        loop {
            let mut tag = [0u8; 1];
            if self.input.read(&mut tag)? == 0 {
                return Ok(None);
            }
            match tag[0] {
                TAG_MEMORY => {
                    let address = self.u32()?;
                    let length = self.u32()? as usize;
                    let mut bytes = vec![0u8; length];
                    self.input.read_exact(&mut bytes)?;
                    // Debugging (env FREY_REPLAY_LOG_MEMORY): memory the console changed between
                    // calls (after the starting snapshot), the CPU's writes the GPU then read
                    if !self.bus.registers.get(0).eq(&u32::MAX) && log_memory() {
                        eprintln!("replay memory {address:08X} {length}");
                    }
                    self.bus.store(address, &bytes);
                }
                TAG_REGISTERS => {
                    for _ in 0..self.u32()? {
                        let (index, value) = (self.u32()?, self.u32()?);
                        self.bus.registers.set(index, value);
                    }
                }
                TAG_GAMMA => {
                    let mut bytes = [0; GAMMA_SNAPSHOT_WORDS * 4];
                    self.input.read_exact(&mut bytes)?;
                    let words = std::array::from_fn(|i| {
                        u32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap())
                    });
                    let gamma = GammaLut::from_snapshot(&words).map_err(|message| {
                        std::io::Error::new(std::io::ErrorKind::InvalidData, message)
                    })?;
                    self.bus.registers.restore_gamma(gamma);
                    self.gamma_snapshot_seen = true;
                }
                TAG_VIZ_QUERY if self.supports_viz => return Ok(Some(Call::VizQuery(self.u32()?))),
                tag @ (TAG_DRAW | TAG_DRAW_VIZ) if tag == TAG_DRAW || self.supports_viz => {
                    let viz = (tag == TAG_DRAW_VIZ).then(|| self.u32()).transpose()?;
                    self.warn_legacy_gamma();
                    let mut opcode = [0u8; 1];
                    self.input.read_exact(&mut opcode)?;
                    let initiator = self.u32()?;
                    return Ok(Some(Call::Draw {
                        viz,
                        opcode: opcode[0],
                        initiator,
                        payload: self.words()?,
                        vertex_shader: self.words()?,
                        pixel_shader: self.words()?,
                    }));
                }
                TAG_FRAME_END => {
                    self.warn_legacy_gamma();
                    return Ok(Some(Call::FrameEnd {
                        front_buffer: self.u32()?,
                    }));
                }
                TAG_IDLE if !self.bus.gpu_owned.is_empty() => return Ok(Some(Call::Idle)),
                tag @ (TAG_REQUEST | TAG_MATERIALIZE) if !self.bus.gpu_owned.is_empty() => {
                    return Ok(Some(Call::GpuRead {
                        physical: self.u32()?,
                        wait: tag == TAG_MATERIALIZE,
                    }));
                }
                TAG_SAMPLE_COUNT => {
                    self.warn_legacy_gamma();
                    return Ok(Some(Call::SampleCount {
                        address: self.u32()?,
                    }));
                }
                other => return Err(std::io::Error::other(format!("unknown event {other}"))),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::display::{
        LutKind, DC_LUT_30_COLOR, DC_LUT_PWL_DATA, DC_LUT_RW_INDEX, DC_LUT_RW_MODE,
        DC_LUT_WRITE_EN_MASK, PWL_SEGMENTS, TABLE_ENTRIES,
    };

    struct NoRenderer;
    impl Renderer for NoRenderer {
        fn draw(&mut self, _bus: &mut dyn GpuBus, _draw: &Draw) -> Result<(), String> {
            Ok(())
        }
    }

    #[test]
    fn recordings_are_numbered_after_the_first() {
        let path = "/sdcard/files/s1.rec";
        assert_eq!(numbered_path(path, 1), path);
        assert_eq!(numbered_path(path, 2), "/sdcard/files/s1-2.rec");
        assert_eq!(numbered_path(path, 10), "/sdcard/files/s1-10.rec");
        assert_eq!(numbered_path("capture", 3), "capture-3");
    }

    #[test]
    fn a_requested_recorder_records_only_when_asked() {
        let request = Arc::new(AtomicU32::new(0));
        let mut recorder =
            RecordingRenderer::on_request(Box::new(NoRenderer), "s1.rec", request.clone());
        assert!(!recorder.due(), "never begins on its own");
        request.store(120, Ordering::Relaxed);
        assert!(recorder.due());
        assert_eq!(recorder.frames, 120, "records the frames asked for");
        assert_eq!(request.load(Ordering::Relaxed), 0, "the request is taken");
        assert!(!recorder.due());
        recorder.recordings = 1;
        recorder.end();
        assert!(!recorder.finished, "waits for the next request");
    }

    #[test]
    fn a_trigger_file_begins_a_recording_each_time_it_appears() {
        let mut timed = RecordingRenderer::new(Box::new(NoRenderer), "s1.rec", Duration::ZERO, 10);
        timed.recordings = 1;
        timed.end();
        assert!(
            timed.finished,
            "a recording by time or frame count is made once"
        );
        let mut triggered =
            RecordingRenderer::new(Box::new(NoRenderer), "s1.rec", Duration::ZERO, 10)
                .when_file("go");
        triggered.recordings = 1;
        triggered.end();
        assert!(!triggered.finished, "waits for the trigger file again");
        triggered.recordings = 2;
        assert_eq!(triggered.current_path(), "s1-2.rec");
    }

    #[test]
    fn recording_spec_parses_seconds_frames_and_trigger_files() {
        assert_eq!(
            RecordingSpec::parse("/tmp/s1.rec,12.5,8"),
            Some(RecordingSpec {
                path: "/tmp/s1.rec".into(),
                trigger: RecordingTrigger::Seconds(12.5),
                frames: 8,
            })
        );
        assert_eq!(
            RecordingSpec::parse("/tmp/s1.rec,f12400,12"),
            Some(RecordingSpec {
                path: "/tmp/s1.rec".into(),
                trigger: RecordingTrigger::Frames(12400),
                frames: 12,
            })
        );
        assert_eq!(
            RecordingSpec::parse("/sdcard/files/s1.rec,file:go"),
            Some(RecordingSpec {
                path: "/sdcard/files/s1.rec".into(),
                trigger: RecordingTrigger::File("/sdcard/files/go".into()),
                frames: 1,
            })
        );
        assert_eq!(
            RecordingSpec::parse("s1.rec,file:/data/local/tmp/go,10"),
            Some(RecordingSpec {
                path: "s1.rec".into(),
                trigger: RecordingTrigger::File("/data/local/tmp/go".into()),
                frames: 10,
            })
        );
        for bad in [
            "",
            ",1,1",
            "s1.rec",
            "s1.rec,-1",
            "s1.rec,file:",
            "s1.rec,f10,2,extra",
        ] {
            assert_eq!(RecordingSpec::parse(bad), None, "rejected {bad:?}");
        }
    }

    #[test]
    fn a_trigger_file_is_taken_away_when_seen() {
        let folder = std::env::temp_dir().join(format!("frey-trigger-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        let trigger = folder.join("go");
        let mut recorder =
            RecordingRenderer::new(Box::new(NoRenderer), "s1.rec", Duration::ZERO, 10)
                .when_file(&trigger.to_string_lossy());
        assert!(!recorder.due());
        std::fs::write(&trigger, b"").unwrap();
        assert!(recorder.due());
        assert!(!trigger.exists());
        assert!(!recorder.due(), "once per appearance");
        // A trigger that cannot be removed (a folder here) ends the recordings
        std::fs::create_dir(&trigger).unwrap();
        assert!(!recorder.due());
        assert!(recorder.finished);
        std::fs::remove_dir_all(&folder).unwrap();
    }

    #[test]
    fn records_the_same_bulk_snapshot_that_the_renderer_reads() {
        struct ViewBus {
            bytes: [u8; 8],
            registers: Registers,
        }
        impl GpuBus for ViewBus {
            fn read_physical(&mut self, physical: u32) -> u32 {
                u32::from_be_bytes(
                    self.physical_bytes(physical, 4)
                        .unwrap()
                        .try_into()
                        .unwrap(),
                )
            }

            fn write_physical(&mut self, physical: u32, value: u32) {
                let start = physical as usize;
                self.bytes[start..start + 4].copy_from_slice(&value.to_be_bytes());
            }

            fn registers(&mut self) -> &mut Registers {
                &mut self.registers
            }

            fn physical_bytes(&self, physical: u32, length: usize) -> Option<&[u8]> {
                let start = physical as usize;
                self.bytes.get(start..start.checked_add(length)?)
            }
        }

        let mut inner = ViewBus {
            bytes: [1, 2, 3, 4, 5, 6, 7, 8],
            registers: Registers::default(),
        };
        let mut memory = [0; 8];
        let mut borrowed = Vec::new();
        let mut bus = RecordingBus {
            inner: &mut inner,
            memory: &mut memory,
            borrowed: &mut borrowed,
            reads: Vec::new(),
        };
        assert_eq!(bus.read_physical_bytes(3, 4), Some(&[4, 5, 6, 7][..]));
        assert_eq!(bus.read_physical_bytes(3, 4), Some(&[4, 5, 6, 7][..]));
        assert_eq!(bus.read_physical_bytes(6, 4), None);
        bus.write_physical(4, 0x090A_0B0C);
        assert_eq!(bus.physical_bytes(3, 4), None);
        assert_eq!(bus.read_physical_bytes(4, 3), Some(&[9, 10, 11][..]));
        assert_eq!(bus.memory, [0, 0, 0, 4, 9, 10, 11, 0]);
        assert_eq!(bus.reads, [(3, vec![4, 5, 6, 7]), (4, vec![9, 10, 11])]);
    }

    #[test]
    fn page_versions_and_dirty_checks_keep_overlapping_ranges_independent() {
        let mut bus = ReplayBus::default();
        assert_eq!(bus.range_version(0, PAGE as u32 * 3), Some(0));
        assert!(bus.page_epochs.is_empty());
        bus.store(PAGE as u32 - 1, &[1, 2]);
        assert_eq!(bus.range_version(0, PAGE as u32), Some(1));
        assert_eq!(bus.range_version(PAGE as u32, PAGE as u32), Some(1));
        assert_eq!(bus.range_version(0, PAGE as u32 * 2), Some(2));
        assert_eq!(bus.range_version(PAGE as u32 * 2, 0), Some(0));
        for (address, bytes) in [(0, PAGE as u32), (0, PAGE as u32 * 2), (PAGE as u32, 1)] {
            assert!(bus.take_dirty(address, bytes));
            assert!(!bus.take_dirty(address, bytes));
        }
        bus.store(PAGE as u32, &[3]);
        assert!(!bus.take_dirty(0, PAGE as u32));
        assert!(bus.take_dirty(0, PAGE as u32 * 2));
        assert!(bus.take_dirty(PAGE as u32, 1));
        assert_eq!(bus.range_version(0, PAGE as u32 * 2), Some(3));
        let mut bytes = [0; 2];
        bus.load(PAGE as u32 - 1, &mut bytes);
        assert_eq!(bytes, [1, 3]);
    }

    #[test]
    fn page_versions_bound_requests_and_writes_to_physical_memory() {
        let mut bus = ReplayBus::default();
        bus.store(PHYSICAL_SIZE as u32 - 1, &[1, 2]);
        assert_eq!(bus.range_version(PHYSICAL_SIZE as u32 - 1, 0), Some(1));
        assert_eq!(
            bus.range_version(PHYSICAL_SIZE as u32 - 1, u32::MAX),
            Some(1)
        );
        assert_eq!(bus.range_version(PHYSICAL_SIZE as u32, u32::MAX), Some(0));
        assert_eq!(bus.range_version(u32::MAX, u32::MAX), Some(0));
        assert_eq!(bus.range_version(0, u32::MAX), Some(1));
        bus.store(PHYSICAL_SIZE as u32, &[3]);
        assert_eq!(bus.range_version(0, u32::MAX), Some(1));
        assert!(bus.take_dirty(u32::MAX, u32::MAX));
        assert!(!bus.take_dirty(u32::MAX, u32::MAX));
        // The public version is the same wrapping u32 sum as before.
        bus.page_epochs[0] = u32::MAX as u64;
        bus.page_epochs[1] = 3;
        assert_eq!(bus.range_version(0, PAGE as u32 * 2), Some(2));
    }

    #[test]
    fn dense_page_versions_match_a_sparse_reference_after_random_writes() {
        const PAGES: usize = 32;
        let mut bus = ReplayBus::default();
        let mut reference = HashMap::<u32, u64>::default();
        let mut random = 0x7456_3123u32;
        for _ in 0..500 {
            random = random.wrapping_mul(1664525).wrapping_add(1013904223);
            let start = random as usize % (PAGE * (PAGES - 1));
            let bytes = vec![0xA5; random as usize % (PAGE + 1)];
            bus.store(start as u32, &bytes);
            if !bytes.is_empty() {
                for page in start / PAGE..=(start + bytes.len() - 1) / PAGE {
                    reference.insert(page as u32, bus.epoch);
                }
            }
            for _ in 0..4 {
                random = random.wrapping_mul(1664525).wrapping_add(1013904223);
                let physical = random % (PAGE * PAGES) as u32;
                let length = random.rotate_left(17) % (PAGE * PAGES) as u32;
                let expected = (physical / PAGE as u32
                    ..=(physical + length.max(1) - 1) / PAGE as u32)
                    .map(|page| reference.get(&page).copied().unwrap_or(0) as u32)
                    .fold(0u32, u32::wrapping_add);
                assert_eq!(bus.range_version(physical, length), Some(expected));
            }
        }
    }

    #[test]
    #[ignore = "local replay range-version microbenchmark; run in release mode"]
    fn benchmark_dense_replay_versions() {
        use std::hint::black_box;
        let mut bus = ReplayBus::default();
        bus.store(0, &[1]);
        let reference: HashMap<u32, u64> = (0..PHYSICAL_SIZE / PAGE)
            .map(|page| (page as u32, page as u64 + 1))
            .collect();
        for (&page, &epoch) in &reference {
            bus.page_epochs[page as usize] = epoch;
        }
        for pages in [1u32, 16, 64, 256, 1024] {
            let mut samples = [Vec::new(), Vec::new()];
            for _ in 0..5 {
                for (variant, times) in samples.iter_mut().enumerate() {
                    let started = Instant::now();
                    for index in 0..10_000u32 {
                        let first = black_box(index * 37 % (PHYSICAL_SIZE / PAGE) as u32);
                        let end = (first + pages).min((PHYSICAL_SIZE / PAGE) as u32);
                        black_box(if variant == 0 {
                            (first..end)
                                .map(|page| reference.get(&page).copied().unwrap_or(0) as u32)
                                .fold(0u32, u32::wrapping_add)
                        } else {
                            bus.range_version(first * PAGE as u32, (end - first) * PAGE as u32)
                                .unwrap()
                        });
                    }
                    times.push(started.elapsed().as_secs_f64() * 1e9 / 10_000.0);
                }
            }
            for times in &mut samples {
                times.sort_by(f64::total_cmp);
            }
            eprintln!(
                "REPLAY_VERSION pages={pages} sparse_ns={:.2} dense_ns={:.2}",
                samples[0][2], samples[1][2]
            );
        }
    }

    struct TestFile(std::path::PathBuf);
    impl TestFile {
        fn new() -> Self {
            static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let id = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            Self(
                std::env::temp_dir()
                    .join(format!("frey-gamma-replay-{}-{id}.rec", std::process::id())),
            )
        }
        fn recording(&self) -> Recording {
            self.version(MAGIC)
        }
        fn version(&self, magic: &[u8; 8]) -> Recording {
            let mut writer = std::io::BufWriter::new(std::fs::File::create(&self.0).unwrap());
            writer.write_all(magic).unwrap();
            Recording {
                out: lz4_flex::frame::FrameEncoder::new(writer),
                memory: Vec::new(),
                borrowed: Vec::new(),
                registers: vec![0; REGISTER_COUNT],
                gamma_revision: None,
                frames_left: 1,
            }
        }
        fn replay(&self) -> Replay {
            Replay::open(self.0.to_str().unwrap()).unwrap()
        }
    }
    impl Drop for TestFile {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }
    fn frame(recording: &mut Recording) {
        recording.out.write_all(&[TAG_FRAME_END]).unwrap();
        recording.out.write_all(&0u32.to_le_bytes()).unwrap();
    }
    fn finish(recording: Recording) {
        recording.out.finish().unwrap().flush().unwrap();
    }
    fn port(registers: &mut Registers, byte_offset: u32, value: u32) {
        registers.set(byte_offset / 4, value);
    }

    #[test]
    fn gamma_snapshot_round_trips_both_nonidentity_ramps_and_write_cursor() {
        let file = TestFile::new();
        let mut registers = Registers::default();
        port(&mut registers, DC_LUT_RW_MODE, 0);
        port(&mut registers, DC_LUT_RW_INDEX, 0);
        for entry in 0..TABLE_ENTRIES as u32 {
            port(
                &mut registers,
                DC_LUT_30_COLOR,
                (entry * 2) << 20 | entry << 10 | (1023 - entry * 3),
            );
        }
        port(&mut registers, DC_LUT_RW_MODE, 1);
        port(&mut registers, DC_LUT_RW_INDEX, 0);
        for segment in 0..PWL_SEGMENTS as u32 {
            for rise in [0x100, 0x80, 0x180] {
                port(&mut registers, DC_LUT_PWL_DATA, rise << 16 | segment * rise);
            }
        }
        port(&mut registers, DC_LUT_WRITE_EN_MASK, 5);
        port(&mut registers, DC_LUT_RW_INDEX, 7);
        port(&mut registers, DC_LUT_PWL_DATA, 0x10001234); // Mid-segment: next write is green.
        let expected = registers.gamma();
        assert!(!expected.is_identity(LutKind::Table) && !expected.is_identity(LutKind::Pwl));
        let mut recording = file.recording();
        recording.write_registers(&registers).unwrap();
        frame(&mut recording);
        finish(recording);
        let mut replay = file.replay();
        assert!(matches!(
            replay.next().unwrap(),
            Some(Call::FrameEnd { .. })
        ));
        assert_eq!(replay.bus.registers.gamma().snapshot(), expected.snapshot());
        assert!(replay.gamma_snapshot_seen && !replay.gamma_warning_shown);
        // Restoring just the colours would miss the active mode, cursor, channel or mask.
        port(&mut registers, DC_LUT_PWL_DATA, 0x18005678);
        port(&mut replay.bus.registers, DC_LUT_PWL_DATA, 0x18005678);
        port(&mut registers, DC_LUT_RW_MODE, 0);
        port(&mut replay.bus.registers, DC_LUT_RW_MODE, 0);
        port(&mut registers, DC_LUT_30_COLOR, 0x003abcde);
        port(&mut replay.bus.registers, DC_LUT_30_COLOR, 0x003abcde);
        assert_eq!(
            replay.bus.registers.gamma().snapshot(),
            registers.gamma().snapshot()
        );
    }

    #[test]
    fn repeated_equal_lut_register_writes_still_record_each_new_ramp() {
        let file = TestFile::new();
        let mut registers = Registers::default();
        port(&mut registers, DC_LUT_30_COLOR, 0x12345678);
        let first = registers.gamma();
        let mut recording = file.recording();
        recording.write_registers(&registers).unwrap();
        frame(&mut recording);
        let raw_registers = recording.registers.clone();
        port(&mut registers, DC_LUT_30_COLOR, 0x12345678); // Same data, next table entry.
        let second = registers.gamma();
        recording.write_registers(&registers).unwrap();
        assert_eq!(
            recording.registers, raw_registers,
            "the ordinary register delta is empty"
        );
        assert_ne!(
            first.output_of(LutKind::Table, 0, 4),
            second.output_of(LutKind::Table, 0, 4)
        );
        frame(&mut recording);
        finish(recording);
        let mut replay = file.replay();
        replay.next().unwrap().unwrap();
        assert_eq!(replay.bus.registers.gamma().snapshot(), first.snapshot());
        replay.next().unwrap().unwrap();
        assert_eq!(replay.bus.registers.gamma().snapshot(), second.snapshot());
    }

    #[test]
    fn repeated_index_write_records_pwl_channel_reset_without_upload() {
        let file = TestFile::new();
        let mut registers = Registers::default();
        port(&mut registers, DC_LUT_RW_MODE, 1);
        port(&mut registers, DC_LUT_RW_INDEX, 0);
        port(&mut registers, DC_LUT_PWL_DATA, 0x10001234); // Next port write would be green.
        let mut recording = file.recording();
        recording.write_registers(&registers).unwrap();
        frame(&mut recording);
        let raw_registers = recording.registers.clone();
        let generation = registers.gamma_generation();
        port(&mut registers, DC_LUT_RW_INDEX, 0); // Same raw register value; next write is red.
        let expected = registers.gamma();
        assert_eq!(
            registers.gamma_generation(),
            generation,
            "no ramp upload occurred"
        );
        recording.write_registers(&registers).unwrap();
        assert_eq!(
            recording.registers, raw_registers,
            "the ordinary register delta is empty"
        );
        frame(&mut recording);
        finish(recording);
        let mut replay = file.replay();
        replay.next().unwrap().unwrap();
        replay.next().unwrap().unwrap();
        assert_eq!(replay.bus.registers.gamma().snapshot(), expected.snapshot());
        port(&mut registers, DC_LUT_PWL_DATA, 0x18005678);
        port(&mut replay.bus.registers, DC_LUT_PWL_DATA, 0x18005678);
        assert_eq!(
            replay.bus.registers.gamma().snapshot(),
            registers.gamma().snapshot(),
            "both resume at the red channel"
        );
    }

    #[test]
    fn ignored_data_then_mode_switch_does_not_become_a_replayed_upload() {
        let file = TestFile::new();
        let mut registers = Registers::default();
        let mut recording = file.recording();
        recording.write_registers(&registers).unwrap();
        frame(&mut recording);
        // The PWL write is ignored in TABLE mode. The raw delta is sorted MODE then DATA,
        // which would apply it in PWL mode without a correcting full-state snapshot.
        port(&mut registers, DC_LUT_PWL_DATA, 0x18005678);
        port(&mut registers, DC_LUT_RW_MODE, 1);
        let expected = registers.gamma();
        assert_eq!(expected.generation, 0);
        assert!(expected.is_identity(LutKind::Pwl));
        recording.write_registers(&registers).unwrap();
        frame(&mut recording);
        finish(recording);
        let mut replay = file.replay();
        replay.next().unwrap().unwrap();
        replay.next().unwrap().unwrap();
        assert_eq!(replay.bus.registers.gamma().snapshot(), expected.snapshot());
        assert_eq!(
            replay.bus.registers.gamma().generation,
            0,
            "an ignored write stays ignored"
        );
    }

    #[test]
    fn visibility_round_trips_in_order_and_old_draws_have_no_visibility_word() {
        let draw = Draw {
            opcode: crate::pm4::opcodes::DRAW_INDX,
            initiator: 7,
            payload: &[8, 9],
            vertex_shader: &[10],
            pixel_shader: &[11],
            vertex_hash: 0,
            pixel_hash: 0,
        };
        for magic in [LEGACY, VERSION_2, MAGIC] {
            let file = TestFile::new();
            let mut recorder = RecordingRenderer::new(Box::new(NoRenderer), "", Duration::ZERO, 1);
            recorder.recording = Some(file.version(magic));
            let mut bus = ReplayBus::default();
            if magic == MAGIC {
                recorder.viz_query(0x81234567);
                recorder.draw_viz(&mut bus, &draw, 0xabcdef01).unwrap();
                recorder.viz_query(0);
            }
            recorder.draw(&mut bus, &draw).unwrap();
            finish(recorder.recording.take().unwrap());
            let mut replay = file.replay();
            if magic == MAGIC {
                assert!(matches!(
                    replay.next().unwrap(),
                    Some(Call::VizQuery(0x81234567))
                ));
                assert!(matches!(replay.next().unwrap(), Some(Call::Draw {
                    viz: Some(0xabcdef01), initiator: 7, payload, vertex_shader, pixel_shader, ..
                }) if payload == [8, 9] && vertex_shader == [10] && pixel_shader == [11]));
                assert!(matches!(replay.next().unwrap(), Some(Call::VizQuery(0))));
            }
            assert!(matches!(
                replay.next().unwrap(),
                Some(Call::Draw {
                    viz: None,
                    initiator: 7,
                    ..
                })
            ));
            assert!(replay.next().unwrap().is_none());
        }
    }

    #[test]
    fn readback_calls_and_idle_round_trip_in_order() {
        let file = TestFile::new();
        let mut recorder = RecordingRenderer::new(Box::new(NoRenderer), "", Duration::ZERO, 1);
        recorder.recording = Some(file.recording());
        let mut bus = ReplayBus::default();
        recorder.request_gpu_read(&mut bus, 0x1000);
        recorder.idle(&mut bus);
        recorder.materialize_gpu_read(&mut bus, 0x2456);
        finish(recorder.recording.take().unwrap());
        let mut replay = file.replay();
        assert!(matches!(
            replay.next().unwrap(),
            Some(Call::GpuRead {
                physical: 0x1000,
                wait: false
            })
        ));
        assert!(matches!(replay.next().unwrap(), Some(Call::Idle)));
        assert!(matches!(
            replay.next().unwrap(),
            Some(Call::GpuRead {
                physical: 0x2456,
                wait: true
            })
        ));
        assert!(replay.next().unwrap().is_none());

        let bus = &mut replay.bus;
        bus.protect_gpu_read(4095, 2);
        assert!(bus.has_gpu_read(0, 1));
        assert!(!bus.has_gpu_read(4095, 0));
        bus.unprotect_gpu_read(1, 1);
        assert!(!bus.has_gpu_read(0, 4096));
        assert!(bus.has_gpu_read(4096, 1));
        assert_eq!(bus.tracked_range_version(0, 4096), Some(0));
        assert_eq!(bus.tracked_range_version(4095, 2), None);
        assert_eq!(bus.range_version(4095, 2), Some(0));
        bus.unprotect_gpu_read(4096, u32::MAX);
        assert!(!bus.has_gpu_read(0, u32::MAX));
        assert_eq!(bus.tracked_range_version(4095, 2), Some(0));
        bus.protect_gpu_read(u32::MAX, u32::MAX);
        assert!(!bus.has_gpu_read(0, u32::MAX));
    }

    #[test]
    fn older_recordings_remain_readable_and_warn_about_missing_gamma() {
        let file = TestFile::new();
        let mut recording = file.version(LEGACY);
        recording.out.write_all(&[TAG_REGISTERS]).unwrap();
        for word in [1, DC_LUT_30_COLOR / 4, 0x3FFFFFFF] {
            recording.out.write_all(&word.to_le_bytes()).unwrap();
        }
        frame(&mut recording);
        finish(recording);
        let mut replay = file.replay();
        replay.bus.protect_gpu_read(0, 4096);
        assert!(!replay.bus.has_gpu_read(0, 1));
        assert!(matches!(
            replay.next().unwrap(),
            Some(Call::FrameEnd { .. })
        ));
        assert!(!replay.gamma_snapshot_seen && replay.gamma_warning_shown);
        // Preserve the old file's available data; the missing ramp cannot be recovered.
        assert_eq!(
            replay.bus.registers.gamma().output_of(LutKind::Table, 0, 0),
            1023
        );
    }

    #[test]
    fn incomplete_gamma_snapshot_is_an_input_error() {
        let file = TestFile::new();
        let mut recording = file.recording();
        recording.out.write_all(&[TAG_GAMMA, 1, 0, 0, 0]).unwrap();
        finish(recording);
        assert_eq!(
            file.replay().next().err().unwrap().kind(),
            std::io::ErrorKind::UnexpectedEof
        );
    }
}
