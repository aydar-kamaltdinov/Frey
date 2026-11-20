//! The XMA decoder hardware for titles with their own XMA code (`memory::xma`): contexts the
//! title kicked are decoded on every audio frame, their output rings filled with PCM.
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

use std::collections::VecDeque;
use frey_gpu::fast_hash::FastMap as HashMap;

use frey_cpu::memory::{Memory, MemoryFault};

use crate::memory::map::{PHYSICAL_64K_BASE, PHYSICAL_MASK};
use crate::memory::xma::CONTEXT_BYTES;
use crate::memory::GuestMemory;

const PACKET_BYTES: u32 = frey_xma::PACKET_BYTES as u32;
const PACKET_BITS: u32 = PACKET_BYTES * 8;
/// The packet header's bits: decoding starts after it
const PACKET_HEADER_BITS: u32 = 32;
const BLOCK_BYTES: u32 = 256;
const SAMPLE_RATES: [u32; 4] = [24_000, 32_000, 44_100, 48_000];

const INPUT_VALID: [u32; 2] = [1 << 20, 1 << 21];
const OUTPUT_VALID: u32 = 1 << 31;
const STEREO: u32 = 1 << 29;
const CURRENT_BUFFER: u32 = 1 << 31;
const OFFSET_MASK: u32 = 0x03FF_FFFF;

/// A context's host side: its decoder and the samples decoded but not yet in the ring
struct Stream {
    decoder: frey_xma::Decoder,
    channels: u32,
    rate: u32,
    pending: VecDeque<i16>,
    /// The input ran out and the decoder was drained (`drain_at_end`); a new packet clears it
    drained: bool,
}

/// What the decoder did, for the report
#[derive(Default, Clone, Copy)]
pub struct XmaCounts {
    pub packets: u64,
    /// Streams whose input ran out, drained then
    pub drains: u64,
    /// Samples the drains gave back (the last frames' tails, lost before)
    pub drained_samples: u64,
    /// Silence added to complete a last block
    pub padded_samples: u64,
}

#[derive(Default)]
pub struct XmaDecoder {
    /// Contexts kicked at least once (decoded every frame until reset or released)
    active: std::collections::BTreeSet<u32>,
    streams: HashMap<u32, Stream>,
    /// Packets that failed to decode (reported once each kind)
    pub errors: u64,
    pub counts: XmaCounts,
}

impl XmaDecoder {
    /// One audio frame: takes the title's kicks and resets, then decodes into every active
    /// context's ring. Nothing happens while the title holds the lock (it reads contexts).
    pub fn run(&mut self, memory: &mut GuestMemory) -> Result<(), MemoryFault> {
        for number in std::mem::take(&mut memory.xma().reset) {
            self.active.remove(&number);
            self.streams.remove(&number);
        }
        self.active.extend(std::mem::take(&mut memory.xma().kicked));
        self.active
            .retain(|number| memory.xma().used.contains(number));
        self.streams
            .retain(|number, _| memory.xma().used.contains(number));
        let (lock, array) = {
            let xma = memory.xma();
            (xma.lock, xma.array)
        };
        if lock == 2 || array == 0 {
            return Ok(());
        }
        let numbers: Vec<u32> = self.active.iter().copied().collect();
        for number in numbers {
            self.run_context(memory, number)?;
        }
        Ok(())
    }

    fn run_context(&mut self, memory: &mut GuestMemory, number: u32) -> Result<(), MemoryFault> {
        let base = PHYSICAL_64K_BASE | (memory.xma().array + number * CONTEXT_BYTES);
        let mut words = [0u32; 10];
        for (index, word) in words.iter_mut().enumerate() {
            *word = memory.read_u32(base + 4 * index as u32)?;
        }
        let original = words;
        if words[1] & OUTPUT_VALID == 0 {
            return Ok(());
        }
        let channels = if words[1] & STEREO != 0 { 2 } else { 1 };
        let rate = SAMPLE_RATES[((words[1] >> 27) & 3) as usize];
        let stream = match self.streams.get_mut(&number) {
            Some(stream) if stream.channels == channels && stream.rate == rate => stream,
            _ => {
                let Some(decoder) = frey_xma::Decoder::new(channels, rate) else {
                    return Ok(());
                };
                self.streams.insert(
                    number,
                    Stream {
                        decoder,
                        channels,
                        rate,
                        pending: VecDeque::new(),
                        drained: false,
                    },
                );
                self.streams.get_mut(&number).expect("inserted")
            }
        };

        let size = (words[0] >> 22) & 31;
        let ring = words[7] & PHYSICAL_MASK;
        if size == 0 || ring == 0 {
            return Ok(());
        }
        let block_samples = (BLOCK_BYTES / 2) as usize;
        let mut write = ((words[0] >> 27) & 31) % size;
        let read = (words[9] & 31) % size;
        let mut output_valid = true;
        while output_valid {
            // Enough samples for a block: decode packets until there are
            while stream.pending.len() < block_samples {
                if next_packet(memory, &mut words, stream, &mut self.errors)? {
                    self.counts.packets += 1;
                    stream.drained = false;
                    continue;
                }
                // The input ran out: the decoder's last frame tail comes out once, and the
                // last block is completed with silence, so the stream's end reaches the ring
                // (without it every voice line lost its last frame or so)
                if !stream.drained {
                    stream.drained = true;
                    let tail: Vec<i16> = match stream.decoder.drain() {
                        Ok(samples) => samples
                            .iter()
                            .map(|v| (v.clamp(-1.0, 1.0) * i16::MAX as f32) as i16)
                            .collect(),
                        Err(_) => Vec::new(),
                    };
                    self.counts.drains += 1;
                    self.counts.drained_samples += tail.len() as u64;
                    stream.pending.extend(tail);
                    let partial = stream.pending.len() % block_samples;
                    if partial != 0 {
                        let padding = block_samples - partial;
                        self.counts.padded_samples += padding as u64;
                        stream.pending.extend(std::iter::repeat_n(0, padding));
                    }
                }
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
            write = (write + 1) % size;
            if write == read {
                output_valid = false;
            }
        }
        words[0] = (words[0] & !(31 << 27)) | (write << 27);
        if !output_valid {
            words[1] &= !OUTPUT_VALID;
        }
        for (index, (&word, &before)) in words.iter().zip(&original).enumerate() {
            if word != before {
                memory.write_u32(base + 4 * index as u32, word)?;
            }
        }
        Ok(())
    }
}

/// Decodes the next packet of the current input buffer into the stream's pending samples,
/// moving to the other buffer when this one is used up; false when no input is left.
fn next_packet(
    memory: &mut GuestMemory,
    words: &mut [u32; 10],
    stream: &mut Stream,
    errors: &mut u64,
) -> Result<bool, MemoryFault> {
    for _ in 0..2 {
        let current = if words[4] & CURRENT_BUFFER != 0 { 1 } else { 0 };
        let packets = words[current] & 0xFFF;
        let valid = words[0] & INPUT_VALID[current] != 0;
        let offset = words[2] & OFFSET_MASK;
        let packet = offset / PACKET_BITS;
        if valid && packet < packets {
            let address =
                PHYSICAL_64K_BASE | ((words[5 + current] & PHYSICAL_MASK) + packet * PACKET_BYTES);
            let mut data = [0u8; frey_xma::PACKET_BYTES];
            memory.read(address, &mut data)?;
            // Header byte 3: packets of other streams to skip after this one
            let skip = data[3] as u32;
            match stream.decoder.decode(&data) {
                Ok(samples) => stream.pending.extend(
                    samples
                        .iter()
                        .map(|v| (v.clamp(-1.0, 1.0) * i16::MAX as f32) as i16),
                ),
                Err(_) => *errors += 1,
            }
            let next = packet + 1 + skip;
            words[2] = (words[2] & !OFFSET_MASK) | (next * PACKET_BITS + PACKET_HEADER_BITS);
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
        words[2] = (words[2] & !OFFSET_MASK) | PACKET_HEADER_BITS;
    }
    Ok(false)
}
