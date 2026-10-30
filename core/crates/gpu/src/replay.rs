//! Recording what the renderer is given, to replay it without the rest of the console
//! (`frey-replay`): rendering fixes are then checked in seconds on a fixed frame instead of
//! running the game to the scene each time.
//!
//! [`RecordingRenderer`] wraps the real renderer. After `start` (real time) it waits for a frame
//! end, then writes: physical memory (non-zero pages) and the whole register file, and for
//! every renderer call the registers changed since the previous call, the memory the call read
//! whose bytes changed since recorded, and the call itself. After `frames` frame ends the file
//! is finished and calls only pass through.
//!
//! [`Replay`] reads a recording back: [`Replay::next`] applies registers and memory to its own
//! [`ReplayBus`] and returns the call to make on a fresh renderer.
//!
//! File: "FREYREC1", then an lz4 frame of events (little-endian): tag u8 —
//! 1 memory (address u32, length u32, bytes), 2 registers (count u32, then index u32 + value u32
//! each), 3 draw (opcode u8, initiator u32, then payload, vertex shader, pixel shader as count
//! u32 + words), 4 frame end (front buffer u32).

use std::collections::HashMap;
use std::io::{Read, Write};
use std::time::{Duration, Instant};

use crate::bus::GpuBus;
use crate::registers::{Registers, REGISTER_COUNT};
use crate::renderer::{Draw, Renderer};

const MAGIC: &[u8; 8] = b"FREYREC1";
/// Physical memory the console has (512 MB)
const PHYSICAL_SIZE: usize = 512 << 20;
const PAGE: usize = 4096;

const TAG_MEMORY: u8 = 1;
const TAG_REGISTERS: u8 = 2;
const TAG_DRAW: u8 = 3;
const TAG_FRAME_END: u8 = 4;
/// ZPASS_DONE (occlusion counts): replayed so the renderer counts the same queries
const TAG_SAMPLE_COUNT: u8 = 5;

type Encoder = lz4_flex::frame::FrameEncoder<std::io::BufWriter<std::fs::File>>;

/// The recorder's state while a recording is open
struct Recording {
    out: Encoder,
    /// Memory as last written to the file (to write only changes)
    memory: Vec<u8>,
    registers: Vec<u32>,
    frames_left: u32,
}

pub struct RecordingRenderer {
    inner: Box<dyn Renderer>,
    path: String,
    start: Instant,
    after: Duration,
    /// Frames to let pass first instead of `after` (0: by time)
    after_frames: u64,
    frames_seen: u64,
    frames: u32,
    recording: Option<Recording>,
    finished: bool,
}

impl RecordingRenderer {
    /// Begins at the first frame end after `frames` frames instead of after a time.
    pub fn after_frames(mut self, frames: u64) -> Self {
        self.after_frames = frames;
        self
    }

    /// Records `frames` frames into `path`, beginning at the first frame end `after` from now.
    pub fn new(inner: Box<dyn Renderer>, path: &str, after: Duration, frames: u32) -> Self {
        Self {
            inner,
            path: path.to_string(),
            start: Instant::now(),
            after,
            after_frames: 0,
            frames_seen: 0,
            frames: frames.max(1),
            recording: None,
            finished: false,
        }
    }

    fn begin(&mut self, bus: &mut dyn GpuBus) -> std::io::Result<()> {
        let file = std::fs::File::create(&self.path)?;
        let mut writer = std::io::BufWriter::new(file);
        writer.write_all(MAGIC)?;
        let mut recording = Recording {
            out: lz4_flex::frame::FrameEncoder::new(writer),
            memory: vec![0; PHYSICAL_SIZE],
            registers: vec![0; REGISTER_COUNT],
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
        println!("recording to {}", self.path);
        Ok(())
    }

    fn end(&mut self) {
        if let Some(recording) = self.recording.take() {
            let finished = recording.out.finish().map_err(std::io::Error::other);
            match finished.and_then(|mut writer| writer.flush()) {
                Ok(()) => println!("recording finished: {}", self.path),
                Err(error) => println!("recording failed: {error}"),
            }
        }
        self.finished = true;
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
        if changed.is_empty() {
            return Ok(());
        }
        self.out.write_all(&[TAG_REGISTERS])?;
        self.out.write_all(&(changed.len() as u32).to_le_bytes())?;
        for (index, value) in changed {
            self.out.write_all(&index.to_le_bytes())?;
            self.out.write_all(&value.to_le_bytes())?;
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
    memory: &'a mut Vec<u8>,
    /// Changed ranges read during the call, written before it
    reads: Vec<(u32, Vec<u8>)>,
}

impl RecordingBus<'_> {
    fn note(&mut self, physical: u32, bytes: &[u8]) {
        let start = physical as usize;
        let Some(slot) = self.memory.get_mut(start..start + bytes.len()) else {
            return;
        };
        if slot != bytes {
            slot.copy_from_slice(bytes);
            self.reads.push((physical, bytes.to_vec()));
        }
    }
}

impl GpuBus for RecordingBus<'_> {
    fn read_physical(&mut self, physical: u32) -> u32 {
        let value = self.inner.read_physical(physical);
        self.note(physical, &value.to_be_bytes());
        value
    }

    fn write_physical(&mut self, physical: u32, value: u32) {
        self.inner.write_physical(physical, value);
    }

    fn registers(&mut self) -> &mut Registers {
        self.inner.registers()
    }

    fn read_bytes(&mut self, physical: u32, out: &mut [u8]) {
        self.inner.read_bytes(physical, out);
        self.note(physical, out);
    }

    fn watch(&mut self, physical: u32, length: u32) {
        self.inner.watch(physical, length);
    }

    fn take_dirty(&mut self, physical: u32, length: u32) -> bool {
        self.inner.take_dirty(physical, length)
    }

    fn range_version(&self, physical: u32, length: u32) -> Option<u32> {
        self.inner.range_version(physical, length)
    }

    fn write_bytes(&mut self, physical: u32, data: &[u8]) {
        self.inner.write_bytes(physical, data);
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
}

impl Renderer for RecordingRenderer {
    fn draw(&mut self, bus: &mut dyn GpuBus, draw: &Draw) -> Result<(), String> {
        self.recorded(
            bus,
            |renderer, bus| renderer.draw(bus, draw),
            |out| {
                out.write_all(&[TAG_DRAW, draw.opcode])?;
                out.write_all(&draw.initiator.to_le_bytes())?;
                write_words(out, draw.payload)?;
                write_words(out, draw.vertex_shader)?;
                write_words(out, draw.pixel_shader)
            },
        )
    }

    fn idle(&mut self, bus: &mut dyn GpuBus) {
        self.inner.idle(bus)
    }

    fn results_pending(&self) -> bool {
        self.inner.results_pending()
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
        } else if !self.finished
            && if self.after_frames > 0 {
                self.frames_seen >= self.after_frames
            } else {
                self.start.elapsed() >= self.after
            }
        {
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

    fn capture(&mut self, address: u32) -> Option<(u32, u32, Vec<u8>)> {
        self.inner.capture(address)
    }

    fn resolved_images(&mut self) -> Vec<(u32, u32, u32, Vec<u8>)> {
        self.inner.resolved_images()
    }

    fn log_lines(&self) -> Vec<String> {
        self.inner.log_lines()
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
    /// Change number of each page (pages never written are 0)
    page_epochs: HashMap<u32, u64>,
    epoch: u64,
    asked: HashMap<(u32, u32), u64>,
    registers: Registers,
}

impl ReplayBus {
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
            self.page_epochs.insert(number, self.epoch);
            (address, rest) = (address + length, &rest[length..]);
        }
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

    fn read_bytes(&mut self, physical: u32, out: &mut [u8]) {
        self.load(physical, out);
    }

    fn take_dirty(&mut self, physical: u32, length: u32) -> bool {
        let first = physical / PAGE as u32;
        let last = (physical + length.max(1) - 1) / PAGE as u32;
        let newest = (first..=last)
            .filter_map(|page| self.page_epochs.get(&page))
            .max()
            .copied()
            .unwrap_or(0);
        let asked = self.asked.insert((physical, length), self.epoch).unwrap_or(0);
        newest > asked || asked == 0
    }

    fn write_bytes(&mut self, physical: u32, data: &[u8]) {
        self.store(physical, data);
    }

    /// The pages' change numbers summed: changes when any of them was written
    fn range_version(&self, physical: u32, length: u32) -> Option<u32> {
        let first = physical / PAGE as u32;
        let last = (physical + length.max(1) - 1) / PAGE as u32;
        Some(
            (first..=last)
                .map(|page| self.page_epochs.get(&page).copied().unwrap_or(0) as u32)
                .fold(0u32, u32::wrapping_add),
        )
    }
}

/// A renderer call read back from a recording
pub enum Call {
    Draw {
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
}

impl Replay {
    pub fn open(path: &str) -> std::io::Result<Self> {
        let mut reader = std::io::BufReader::new(std::fs::File::open(path)?);
        let mut magic = [0u8; 8];
        reader.read_exact(&mut magic)?;
        if &magic != MAGIC {
            return Err(std::io::Error::other("not a Frey recording"));
        }
        Ok(Self {
            input: lz4_flex::frame::FrameDecoder::new(reader),
            bus: ReplayBus::default(),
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
                    self.bus.store(address, &bytes);
                }
                TAG_REGISTERS => {
                    for _ in 0..self.u32()? {
                        let (index, value) = (self.u32()?, self.u32()?);
                        self.bus.registers.set(index, value);
                    }
                }
                TAG_DRAW => {
                    let mut opcode = [0u8; 1];
                    self.input.read_exact(&mut opcode)?;
                    let initiator = self.u32()?;
                    return Ok(Some(Call::Draw {
                        opcode: opcode[0],
                        initiator,
                        payload: self.words()?,
                        vertex_shader: self.words()?,
                        pixel_shader: self.words()?,
                    }));
                }
                TAG_FRAME_END => {
                    return Ok(Some(Call::FrameEnd {
                        front_buffer: self.u32()?,
                    }))
                }
                TAG_SAMPLE_COUNT => return Ok(Some(Call::SampleCount { address: self.u32()? })),
                other => return Err(std::io::Error::other(format!("unknown event {other}"))),
            }
        }
    }
}
