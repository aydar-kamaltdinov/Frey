// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! The XMA decoder hardware for titles with their own XMA code (`xma`: its registers): the
//! queued contexts are decoded between CPU quanta, filling output rings with PCM.
//!
//! Context words (as the CPU reads them; Obsidian "Frey/16 Звук XMA", from Beyond Good &
//! Evil HD's driver at 82736A38..82737430):
//! - w0: bits 0-11 input buffer 0 packets, 12-19 loop count, 20/21 input buffer 0/1 valid,
//!   22-26 output ring size (256-byte blocks), 27-31 output write offset (blocks)
//! - w1: bits 0-11 input buffer 1 packets, 27-28 sample rate (24000, 32000, 44100, 48000),
//!   29 stereo, 31 output ring valid (has free space; cleared when full)
//! - w2: bits 0-25 input read offset (bits, in the current buffer)
//! - w3, w4: bits 0-25 loop start, loop end (bits); w4 bit 31: current input buffer
//! - w5, w6: input buffers 0 and 1 (physical); w7: output ring (physical)
//! - w9: bits 0-4 output read offset (blocks; the title's)
//!
//! Output: big-endian 16-bit samples, channels interleaved. Loops are not applied yet.
//!
//! Decoding goes frame by frame (512 samples a channel): a frame is decoded only when the
//! ring has room for more samples, and the input read offset (w2) is then the start of the
//! next frame not decoded yet (`xma_frames` finds the starts). Decoding whole packets ahead
//! moved the offset a packet on while the ring took a fraction of it; Forza Horizon 2's own
//! driver, which asks for 1024 samples at a time and reads the offset back, heard only the
//! first 20 ms of every packet (no impact sounds, clicks).
//!
//! No two sides change a context at once: the decoder works on a context only between
//! `XmaHardware::begin` and `end`, which a title's driver sees in the busy register and waits
//! out, and only on enabled contexts, which the driver disables before it touches them.

use frey_gpu::fast_hash::FastMap as HashMap;
use std::collections::VecDeque;

use frey_cpu::memory::{Memory, MemoryFault};

use super::map::{PHYSICAL_64K_BASE, PHYSICAL_MASK};
use super::xma::{Batch, ContextMask, Service, CONTEXT_BYTES};
use super::GuestMemory;

use super::xma_frames::{packet_frames, HEADER_BITS as PACKET_HEADER_BITS, PACKET_BITS};

const PACKET_BYTES: u32 = frey_xma::PACKET_BYTES as u32;
/// Steps `next_frame` takes at most for one frame: packets sent and frames passed over
const NEXT_FRAME_STEPS: u32 = 64;
const BLOCK_BYTES: u32 = 256;
/// Samples a channel the console's decoder puts out for every frame it takes, from the first
const FRAME_SAMPLES: usize = 512;
/// Samples a channel FFmpeg leaves out of a new stream besides its first frame
const FFMPEG_SKIPPED_SAMPLES: usize = 64;
const SAMPLE_RATES: [u32; 4] = [24_000, 32_000, 44_100, 48_000];

pub(crate) const INPUT_VALID: [u32; 2] = [1 << 20, 1 << 21];
pub(crate) const OUTPUT_VALID: u32 = 1 << 31;
pub(crate) const STEREO: u32 = 1 << 29;
pub(crate) const CURRENT_BUFFER: u32 = 1 << 31;
pub(crate) const OFFSET_MASK: u32 = 0x03FF_FFFF;
pub(crate) const PACKET_COUNT_MASK: u32 = 0xFFF;
/// w0 bits 12-19 once shifted down
const LOOP_COUNT_MASK: u32 = 0xFF;
const WRITE_OFFSET_MASK: u32 = 31 << 27;
/// A context's host side: its decoder and the samples decoded but not yet in the ring
struct Stream {
    decoder: frey_xma::Decoder,
    channels: u32,
    rate: u32,
    /// Output ring physical address this stream was decoding into (a change means a new voice)
    ring: u32,
    pending: VecDeque<i16>,
    /// Nothing came from the decoder yet: FFmpeg gives nothing for a stream's first frame (it
    /// only overlaps the next) and 64 samples less for the second. The console gives 512 for
    /// each, so silence stands for them (`next_frame`). Titles count on it: Fight Night Round
    /// 3 (8243D790) waits in a loop for every sample of a stream, skipping its lead-in itself
    fresh: bool,
    /// Samples written to the output ring so far
    delivered: u64,
    /// The last look for a packet found none (the title's input is used up)
    input_ended: bool,
    /// Frames sent to the decoder and not received yet, in order
    frames: VecDeque<SentFrame>,
    /// The next packet to send, in the current input buffer; the last one sent
    next_packet: u32,
    sent_packet: u32,
    /// Bit in its packet where decoding starts after the title placed the read offset: the
    /// frames before it are decoded and thrown away
    start_bit: u32,
    /// The read offset and current buffer last put in the context: other values there mean
    /// the title moved them (`follow_title`)
    reported: Option<(u32, bool)>,
}

/// A frame the decoder holds: where it begins
#[derive(Clone, Copy)]
struct SentFrame {
    /// Bit position in its input buffer
    position: u32,
    /// The input buffer (0 or 1)
    buffer: usize,
    /// Before the read offset the title set: not for the output
    skipped: bool,
}

impl Stream {
    /// Takes up the title's read position when it is not the one this stream left there: a
    /// new stream, or the title moved the offset or changed buffers. From a packet's start
    /// the decoder keeps its state (a stream fed on, buffer after buffer); from inside a
    /// packet it starts anew (a seek; an assumption, as is keeping the state at a packet's
    /// start).
    fn follow_title(&mut self, words: &[u32; 10]) {
        let position = (words[2] & OFFSET_MASK, words[4] & CURRENT_BUFFER != 0);
        if self.reported == Some(position) {
            return;
        }
        self.next_packet = position.0 / PACKET_BITS;
        self.sent_packet = self.next_packet;
        self.start_bit = position.0 % PACKET_BITS;
        self.frames.clear();
        if self.reported.is_some() && self.start_bit != PACKET_HEADER_BITS {
            self.decoder.flush();
            self.fresh = true;
            self.pending.clear();
        }
        self.reported = Some(position);
    }

    /// The read offset to show the title: the start of the next frame not decoded yet, or
    /// where reading goes on when that frame began in a buffer already given back
    fn read_offset(&self, current: usize) -> u32 {
        match self.frames.front() {
            Some(frame) if frame.buffer == current => frame.position,
            Some(_) => self.sent_packet * PACKET_BITS + PACKET_HEADER_BITS,
            None => self.next_packet * PACKET_BITS + PACKET_HEADER_BITS,
        }
    }
}

/// What the decoder does around a change of a context (`GuestMemory::with_xma_context`)
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Then {
    /// Goes on with the context after it, if it is enabled
    Decode,
    /// Leaves it alone
    Nothing,
}

/// What the decoder did, for the report
#[derive(Default, Clone, Copy)]
pub struct XmaCounts {
    pub packets: u64,
    /// Streams begun: a context decoded for the first time, or again with another ring,
    /// rate or channel count
    pub streams: u64,
    /// Of them, streams whose context asks for loops (w0 bits 12-19; loops are not applied)
    pub looping_streams: u64,
    /// Of them, streams whose first read offset is not a packet's start (the whole packet is
    /// decoded all the same)
    pub mid_packet_starts: u64,
    /// Decoders that could not be made (the context stays silent)
    pub decoder_failures: u64,
    /// Contexts in an enable the decoder did not take up: disabled again already, or the
    /// lock register held (they are taken up at its release)
    pub left_alone: u64,
    /// Contexts decoded because their driver took them back while still queued
    /// (`GuestMemory::finish_xma`)
    pub read_back_early: u64,
    /// Streams the title reset or released with decoded samples not yet in the ring
    pub cut_streams: u64,
    pub cut_samples: u64,
    /// Of the cut streams: those whose input was used up (their end was still on its way to
    /// the ring: a lost tail), and those that had put nothing in the ring at all (unheard)
    pub cut_after_input_end: u64,
    pub cut_after_input_end_samples: u64,
    pub cut_unheard: u64,
    /// Times an output ring filled up (the title was not taking the samples)
    pub rings_filled: u64,
    /// Most contexts decoded on one audio frame
    pub most_active: u64,
    /// Frames received from the decoder, and the most samples (all channels) one of them had:
    /// more than 1024 means the decoder gives out more than a frame at a time
    pub frames: u64,
    pub largest_frame: u64,
}

#[derive(Default)]
pub struct XmaDecoder {
    streams: HashMap<u32, Stream>,
    /// Exactly the keys of streams, for bulk release and reset at batch start.
    active: ContextMask,
    /// Packets that failed to decode (reported once each kind)
    pub errors: u64,
    pub counts: XmaCounts,
    /// Debugging (`trace`): events printed so far, and contexts whose stream began this frame
    trace_events: u64,
    traced_starts: Vec<u32>,
    /// Times the decoder ran (`run` calls)
    runs: u64,
}

impl XmaDecoder {
    /// Decodes into the rings of `contexts`, which a title just enabled (or all enabled
    /// ones, when it released the lock register). Streams of contexts the title made anew or
    /// gave back end first.
    pub(super) fn run(
        &mut self,
        memory: &mut GuestMemory,
        batch: Batch,
        service: &mut Service,
    ) -> Result<(), MemoryFault> {
        self.runs += 1;
        let retired = self.active.retire(&batch.used, &batch.reset);
        for number in retired.iter() {
            let stream = self.streams.remove(&number).expect("active XMA stream");
            if batch.reset.contains(number) {
                let line = format!(
                    "reset with {} samples pending, {} delivered, input ended {}",
                    stream.pending.len(),
                    stream.delivered,
                    stream.input_ended
                );
                self.trace(memory, number, &line);
            }
            Self::note_cut(&mut self.counts, &stream);
        }
        self.counts.most_active = self.counts.most_active.max(u64::from(batch.enabled));
        for number in batch.contexts.iter() {
            let kernel_driven = {
                let mut hw = memory.xma();
                if !hw.begin(number) {
                    self.counts.left_alone += 1;
                    continue;
                }
                hw.kernel_driven.contains(number)
            };
            let done = self.run_context(memory, number, kernel_driven);
            service.wake |= memory.xma().end();
            service.wrote_memory |= done?;
        }
        for number in std::mem::take(&mut self.traced_starts) {
            self.trace(memory, number, "stream begun, after its first frame");
        }
        Ok(())
    }

    /// Debugging (env FREY_XMA_TRACE=<first>-<last>): prints the stream events numbered so,
    /// each with its context's ten words as they are now
    fn trace(&mut self, memory: &mut GuestMemory, number: u32, what: &str) {
        static RANGE: std::sync::OnceLock<Option<(u64, u64)>> = std::sync::OnceLock::new();
        let range = RANGE.get_or_init(|| {
            let text = std::env::var("FREY_XMA_TRACE").ok()?;
            let (first, last) = text.split_once('-')?;
            Some((first.parse().ok()?, last.parse().ok()?))
        });
        let Some((first, last)) = *range else {
            return;
        };
        self.trace_events += 1;
        if self.trace_events < first || self.trace_events > last {
            return;
        }
        let base = PHYSICAL_64K_BASE | (memory.xma_array_base() + number * CONTEXT_BYTES);
        let words: Vec<String> = (0..10)
            .map(|index| {
                memory
                    .read_u32(base + 4 * index)
                    .map_or("????????".into(), |w| format!("{w:08X}"))
            })
            .collect();
        eprintln!(
            "xma trace {}: context {number}: {what}; words {}",
            self.trace_events,
            words.join(" ")
        );
    }

    /// Counts a stream that ends by the title's reset or release while holding samples
    fn note_cut(counts: &mut XmaCounts, stream: &Stream) {
        if stream.pending.is_empty() {
            return;
        }
        counts.cut_streams += 1;
        counts.cut_samples += stream.pending.len() as u64;
        if stream.input_ended {
            counts.cut_after_input_end += 1;
            counts.cut_after_input_end_samples += stream.pending.len() as u64;
        }
        if stream.delivered == 0 {
            counts.cut_unheard += 1;
        }
    }

    fn run_context(
        &mut self,
        memory: &mut GuestMemory,
        number: u32,
        kernel_driven: bool,
    ) -> Result<bool, MemoryFault> {
        let array = memory.xma_array_base();
        if array == 0 {
            return Ok(false);
        }
        let base = PHYSICAL_64K_BASE | (array + number * CONTEXT_BYTES);
        // A kick with no output buffer cannot consume any input. The title
        // may re-enable these voices on every pass through its audio mixer.
        let output = memory.read_u32(base + 4)?;
        if output & OUTPUT_VALID == 0 {
            self.trace(memory, number, "waiting: output not valid");
            return Ok(false);
        }
        let mut words = [0u32; 10];
        words[0] = memory.read_u32(base)?;
        words[1] = output;
        for (index, word) in words.iter_mut().enumerate().skip(2) {
            *word = memory.read_u32(base + 4 * index as u32)?;
        }
        let original = words;
        let size = (words[0] >> 22) & 31;
        let ring = words[7] & PHYSICAL_MASK;
        if size == 0 || ring == 0 {
            return Ok(false);
        }
        let channels = if words[1] & STEREO != 0 { 2 } else { 1 };
        let rate = SAMPLE_RATES[((words[1] >> 27) & 3) as usize];
        // A different output ring means the context was repurposed for a new voice without
        // hitting RESET: recreate the stream so leftover samples never leak into it.
        let stream = match self.streams.get_mut(&number) {
            Some(stream)
                if stream.channels == channels && stream.rate == rate && stream.ring == ring =>
            {
                stream
            }
            _ => {
                let Some(decoder) = frey_xma::Decoder::new(channels, rate) else {
                    self.counts.decoder_failures += 1;
                    return Ok(false);
                };
                self.counts.streams += 1;
                self.traced_starts.push(number);
                if (words[0] >> 12) & LOOP_COUNT_MASK != 0 {
                    self.counts.looping_streams += 1;
                }
                if (words[2] & OFFSET_MASK) % PACKET_BITS != PACKET_HEADER_BITS {
                    self.counts.mid_packet_starts += 1;
                }
                self.active.insert(number);
                self.streams.insert(
                    number,
                    Stream {
                        decoder,
                        channels,
                        rate,
                        ring,
                        pending: VecDeque::new(),
                        fresh: true,
                        delivered: 0,
                        input_ended: false,
                        frames: VecDeque::new(),
                        next_packet: 0,
                        sent_packet: 0,
                        start_bit: PACKET_HEADER_BITS,
                        reported: None,
                    },
                );
                self.streams.get_mut(&number).expect("inserted")
            }
        };

        stream.follow_title(&words);
        let block_samples = (BLOCK_BYTES / 2) as usize;
        let mut write = ((words[0] >> 27) & 31) % size;
        let read = (words[9] & 31) % size;
        // A title on the kernel's calls gets all blocks but one: equal offsets mean an empty
        // ring to it. Filled up to the read offset, NFS MW's voices never took the samples
        // and loading a race hung, now and then
        let reserved = u32::from(kernel_driven);
        let full = (read + size - reserved) % size;
        let mut output_valid = reserved == 0 || write != full;
        let mut wrote_samples = false;
        while output_valid {
            // Enough samples for a block: decode frames until there are
            while stream.pending.len() < block_samples {
                if next_frame(
                    memory,
                    &mut words,
                    stream,
                    &mut self.errors,
                    &mut self.counts,
                )? {
                    stream.input_ended = false;
                    continue;
                }
                stream.input_ended = true;
                break;
            }
            if stream.pending.len() < block_samples {
                break;
            }
            let at = PHYSICAL_64K_BASE | (ring + write * BLOCK_BYTES);
            for index in 0..block_samples as u32 {
                let sample = stream.pending.pop_front().unwrap_or(0) as u16;
                memory.write_u16(at + 2 * index, sample)?;
            }
            dump_block(number, stream, memory, at, self.runs);
            wrote_samples = true;
            stream.delivered += block_samples as u64;
            write = (write + 1) % size;
            if write == full {
                output_valid = false;
            }
        }
        words[0] = (words[0] & !WRITE_OFFSET_MASK) | (write << 27);
        if !output_valid {
            words[1] &= !OUTPUT_VALID;
            self.counts.rings_filled += 1;
        }
        let position = (words[2] & OFFSET_MASK, words[4] & CURRENT_BUFFER != 0);
        if words == original {
            stream.reported = Some(position);
            return Ok(wrote_samples);
        }
        for (index, (&word, &before)) in words.iter().zip(&original).enumerate() {
            if word != before {
                memory.write_u32(base + 4 * index as u32, word)?;
            }
        }
        stream.reported = Some(position);
        Ok(true)
    }
}

/// Debugging (env FREY_XMA_PCM_DUMP=<directory>): every block put in an output ring is
/// appended to <directory>/c<context>-<rate>-<channels>.pcm as the decoder run number (u32,
/// little-endian) and the block's 256 bytes as the title sees them (big-endian samples)
fn dump_block(number: u32, stream: &Stream, memory: &mut GuestMemory, at: u32, run: u64) {
    static DIRECTORY: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    let Some(directory) = DIRECTORY.get_or_init(|| std::env::var("FREY_XMA_PCM_DUMP").ok()) else {
        return;
    };
    let mut block = [0u8; BLOCK_BYTES as usize];
    if memory.read(at, &mut block).is_err() {
        return;
    }
    let path = format!(
        "{directory}/c{number}-{}-{}.pcm",
        stream.rate, stream.channels
    );
    use std::io::Write;
    if let Ok(mut file) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
    {
        let _ = file.write_all(&(run as u32).to_le_bytes());
        let _ = file.write_all(&block);
    }
}

/// Decodes the stream's next frame into its pending samples, sending the decoder the next
/// packet when it has no frame left, and puts the new read offset in `words`; false when
/// no input is left.
fn next_frame(
    memory: &mut GuestMemory,
    words: &mut [u32; 10],
    stream: &mut Stream,
    errors: &mut u64,
    counts: &mut XmaCounts,
) -> Result<bool, MemoryFault> {
    for _ in 0..NEXT_FRAME_STEPS {
        let (received, failed) = match stream.decoder.receive() {
            Ok(samples) => (samples.len(), false),
            Err(_) => (0, true),
        };
        if failed {
            *errors += 1;
            stream.frames.pop_front();
            continue;
        }
        if received > 0 {
            counts.frames += 1;
            counts.largest_frame = counts.largest_frame.max(received as u64);
            let skipped = stream.frames.pop_front().is_some_and(|frame| frame.skipped);
            if !skipped {
                let samples = stream.decoder.last_frame(received);
                stream.pending.extend(
                    samples
                        .iter()
                        .map(|v| (v.clamp(-1.0, 1.0) * i16::MAX as f32) as i16),
                );
            }
            show_read_offset(words, stream);
            if skipped {
                continue;
            }
            return Ok(true);
        }
        let sent = send_packet(memory, words, stream, errors)?;
        show_read_offset(words, stream);
        if !sent {
            return Ok(false);
        }
        counts.packets += 1;
        if stream.fresh && !stream.frames.is_empty() {
            stream.fresh = false;
            let skipped = stream.frames.pop_front().is_some_and(|frame| frame.skipped);
            let frame = if skipped { 0 } else { FRAME_SAMPLES };
            let silence = (frame + FFMPEG_SKIPPED_SAMPLES) * stream.channels as usize;
            stream.pending.extend(std::iter::repeat_n(0, silence));
            show_read_offset(words, stream);
            if !skipped {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

/// Puts the stream's read offset (`Stream::read_offset`) in the context words
fn show_read_offset(words: &mut [u32; 10], stream: &Stream) {
    let current = if words[4] & CURRENT_BUFFER != 0 { 1 } else { 0 };
    words[2] = (words[2] & !OFFSET_MASK) | (stream.read_offset(current) & OFFSET_MASK);
}

/// Sends the decoder the next packet of the current input buffer, moving to the other buffer
/// when this one is used up; false when no input is left.
fn send_packet(
    memory: &mut GuestMemory,
    words: &mut [u32; 10],
    stream: &mut Stream,
    errors: &mut u64,
) -> Result<bool, MemoryFault> {
    for _ in 0..2 {
        let current = if words[4] & CURRENT_BUFFER != 0 { 1 } else { 0 };
        let packets = words[current] & PACKET_COUNT_MASK;
        let valid = words[0] & INPUT_VALID[current] != 0;
        let packet = stream.next_packet;
        if valid && packet < packets {
            let address =
                PHYSICAL_64K_BASE | ((words[5 + current] & PHYSICAL_MASK) + packet * PACKET_BYTES);
            let mut data = [0u8; frey_xma::PACKET_BYTES];
            memory.read(address, &mut data)?;
            let found = packet_frames(&data);
            // The decoder asked for a packet, so it has given out every frame but one that
            // runs on into this packet; any other still listed was lost to an error
            let continued = stream
                .frames
                .pop_back()
                .filter(|_| found.previous_frame_bits != 0);
            stream.frames.clear();
            stream.frames.extend(continued);
            let start_bit = std::mem::replace(&mut stream.start_bit, PACKET_HEADER_BITS);
            stream
                .frames
                .extend(found.starts.iter().map(|&at| SentFrame {
                    position: packet * PACKET_BITS + at,
                    buffer: current,
                    skipped: at < start_bit,
                }));
            if stream.decoder.send(&data).is_err() {
                *errors += 1;
                stream.frames.clear();
            }
            stream.sent_packet = packet;
            stream.next_packet = packet + 1 + found.skip_packets;
            return Ok(true);
        }
        // This buffer is used up (or was never given): it goes back to the title, and the
        // other one is read from its start
        if valid {
            words[0] &= !INPUT_VALID[current];
        }
        let other = 1 - current;
        if words[0] & INPUT_VALID[other] == 0 {
            return Ok(false);
        }
        words[4] = if other == 1 {
            words[4] | CURRENT_BUFFER
        } else {
            words[4] & !CURRENT_BUFFER
        };
        stream.next_packet = 0;
        stream.sent_packet = 0;
    }
    Ok(false)
}
