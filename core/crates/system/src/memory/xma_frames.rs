// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Where the frames of an XMA packet begin, so the decoder can say how far into its input it
//! has read after each frame (`xma_decoder`): the console's decoder stops when its output ring
//! is full, and titles read the input offset back to know what it has used.
//!
//! A packet is 2048 bytes. Its first 32 bits, most significant first: 6 bits frame count,
//! 15 bits that still belong to the frame begun in the packet before, 3 bits of metadata,
//! 8 bits packets of other streams to skip after this one. Frames follow, each starting with
//! its own length in bits (15 bits, the length field included); the last one may run on into
//! the next packet. A length of zero, or one that is all ones, is padding to the packet's end.
//! (Layout as FFmpeg's XMA2 packet parser reads it, libavcodec/wmaprodec.c.)

/// Bits of a packet
pub const PACKET_BITS: u32 = 2048 * 8;
/// Bits of the packet header; frame data starts after it
pub const HEADER_BITS: u32 = 32;
/// Bits of a frame's length field
const LENGTH_BITS: u32 = 15;
/// The length field of padding
const PADDING_LENGTH: u32 = (1 << LENGTH_BITS) - 1;
/// Header fields: position and size in bits
const PREVIOUS_FRAME_BITS_AT: u32 = 6;
const SKIP_PACKETS_AT: u32 = 24;
const SKIP_PACKETS_BITS: u32 = 8;

/// What a packet holds
#[derive(Debug, PartialEq, Eq)]
pub struct PacketFrames {
    /// Bits after the header that end the frame begun in the packet before (0: none)
    pub previous_frame_bits: u32,
    /// Bit positions in the packet where frames begin, in order
    pub starts: Vec<u32>,
    /// The last of them runs on into the next packet
    pub last_continues: bool,
    /// Packets of other streams between this one and the stream's next
    pub skip_packets: u32,
}

/// `count` bits of `data` from bit `at`, most significant first
fn bits(data: &[u8], at: u32, count: u32) -> u32 {
    (at..at + count).fold(0, |value, bit| {
        let byte = data[(bit / 8) as usize];
        value << 1 | u32::from(byte >> (7 - bit % 8) & 1)
    })
}

/// The frames of one packet (`data`: its 2048 bytes)
pub fn packet_frames(data: &[u8]) -> PacketFrames {
    let previous_frame_bits = bits(data, PREVIOUS_FRAME_BITS_AT, LENGTH_BITS);
    let skip_packets = bits(data, SKIP_PACKETS_AT, SKIP_PACKETS_BITS);
    let mut frames = PacketFrames {
        previous_frame_bits,
        starts: Vec::new(),
        last_continues: false,
        skip_packets,
    };
    let mut at = HEADER_BITS + previous_frame_bits;
    while at + LENGTH_BITS <= PACKET_BITS {
        let length = bits(data, at, LENGTH_BITS);
        if length == 0 || length == PADDING_LENGTH {
            break;
        }
        frames.starts.push(at);
        if at + length > PACKET_BITS {
            frames.last_continues = true;
            break;
        }
        at += length;
    }
    frames
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Writes `count` bits of `value` at bit `at`
    fn put(data: &mut [u8], at: u32, count: u32, value: u32) {
        for index in 0..count {
            let bit = at + index;
            if value >> (count - 1 - index) & 1 != 0 {
                data[(bit / 8) as usize] |= 1 << (7 - bit % 8);
            }
        }
    }

    #[test]
    fn frames_follow_the_previous_frames_tail_until_padding() {
        let mut data = vec![0u8; 2048];
        put(&mut data, PREVIOUS_FRAME_BITS_AT, LENGTH_BITS, 100);
        put(&mut data, SKIP_PACKETS_AT, SKIP_PACKETS_BITS, 3);
        put(&mut data, 132, LENGTH_BITS, 4000);
        put(&mut data, 4132, LENGTH_BITS, 5000);
        put(&mut data, 9132, LENGTH_BITS, PADDING_LENGTH);
        let frames = packet_frames(&data);
        assert_eq!(frames.previous_frame_bits, 100);
        assert_eq!(frames.skip_packets, 3);
        assert_eq!(frames.starts, [132, 4132]);
        assert!(!frames.last_continues);
    }

    #[test]
    fn the_last_frame_may_run_into_the_next_packet() {
        let mut data = vec![0u8; 2048];
        put(&mut data, 32, LENGTH_BITS, 16000);
        put(&mut data, 16032, LENGTH_BITS, 9000);
        let frames = packet_frames(&data);
        assert_eq!(frames.starts, [32, 16032]);
        assert!(frames.last_continues);
    }
}
