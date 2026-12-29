// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

use super::*;

/// Halo: CE Anniversary's texture mover (vs cc45afff): eight 8-byte elements a vertex
#[rustfmt::skip]
const MOVER: [u32; 84] = [
    0xf5556005, 0x400b1203, 0x12003025,
    0x00000002, 0x600fc600, 0x12000000,
    0x00000002, 0x5015c600, 0x12000000,
    0x00000000, 0x101ac200, 0x12000000,
    0x00000000, 0x0005c400, 0x22000000,
    0x3df88000, 0x001a24c1, 0x00000010,
    0x05f87000, 0x401a24c1, 0x00000210,
    0x05f86000, 0x401a24c1, 0x00000410,
    0x05f85000, 0x401a24c1, 0x00000610,
    0x3df84000, 0x001a24c1, 0x00000810,
    0x05f83000, 0x401a24c1, 0x00000a10,
    0x05f82000, 0x401a24c1, 0x00000c10,
    0x05f81000, 0x401a24c1, 0x00000e10,
    0xc8010000, 0x026c6c00, 0xa0000100,
    0xa8100000, 0x00000000, 0xc20000ff,
    0xc80f8020, 0x006c6000, 0x8b00ff00,
    0xc80f8021, 0x00000000, 0xe2080800,
    0xc80f8022, 0x00000000, 0xe2070700,
    0xc80f8023, 0x00000000, 0xe2060600,
    0xc80f8024, 0x00000000, 0xe2050500,
    0xb0100000, 0x000000c0, 0xc20000ff,
    0xc80f8020, 0x006c6000, 0x8b00ff00,
    0xc80f8021, 0x00000000, 0xe2040400,
    0xc80f8022, 0x00000000, 0xe2030300,
    0xc80f8023, 0x00000000, 0xe2020200,
    0xc80f8024, 0x00000000, 0xe2010100,
    0xc80f803e, 0x046c6c00, 0xa580ff00,
    0x00000000, 0x00000000, 0x00000000,
];
const STREAM: u32 = 0;
const FIRST_INDEX: u32 = 1;
const FACTORS: u32 = 255;
const BUFFER: u32 = reg::FETCH_CONSTANTS + 2 * 95;
const SOURCE: u32 = 0x0F48_1000;
const DESTINATION: u32 = 0x0F46_D000;
const BUFFER_BYTES: u32 = 0x16_0000;
const VERTICES: u32 = BUFFER_BYTES / 64;
/// Byte orders of the buffer (8 in 32) and of the export (8 in 16)
const BUFFER_ORDER: u32 = 2;
const EXPORT_ORDER: u32 = 1;

/// The registers of the game's own draw, with `changes` on top
fn copied(words: &[u32], count: u32, changes: &[(u32, u32)]) -> Option<MemoryCopy> {
    let float = |vector: u32, channel: u32| reg::FLOAT_CONSTANTS + 4 * vector + channel;
    let biased = |value: u32| (EXPORT_BIAS as f32 + value as f32).to_bits();
    let format = FORMAT_16_16_16_16 << 8 | EXPORT_UNSIGNED_INTEGER | EXPORT_ORDER;
    let mut registers = vec![
        (float(STREAM, 0), 0x4000_0000 | DESTINATION >> 2),
        (float(STREAM, 1), biased(0)),
        (float(STREAM, 2), biased(format)),
        (float(STREAM, 3), biased(BUFFER_BYTES / 8)),
        (float(FIRST_INDEX, 0), 0),
        (float(FACTORS, 0), 0f32.to_bits()),
        (float(FACTORS, 1), 1f32.to_bits()),
        (float(FACTORS, 2), 4f32.to_bits()),
        (float(FACTORS, 3), 8f32.to_bits()),
        (BUFFER, SOURCE | 3),
        (BUFFER + 1, BUFFER_BYTES | BUFFER_ORDER),
    ];
    registers.extend(changes);
    let register = |wanted| {
        let mut values = registers.iter().rev();
        values
            .find(|&&(register, _)| register == wanted)
            .map_or(0, |&(_, value)| value)
    };
    Mover::new(words)?.copy(0, count, &register)
}

#[test]
fn a_shader_that_moves_memory_is_one_copy() {
    let whole = MemoryCopy {
        source: SOURCE,
        destination: DESTINATION,
        bytes: BUFFER_BYTES,
    };
    assert_eq!(copied(&MOVER, VERTICES, &[]), Some(whole));
    let part = MemoryCopy { bytes: 64, ..whole };
    assert_eq!(copied(&MOVER, 1, &[]), Some(part));
}

#[test]
fn a_mini_fetch_uses_the_index_of_the_full_fetch() {
    let mut words = MOVER;
    // Select R8 (the first fetch's destination) in the unused source field.
    words[6 * 3] |= 8 << 5;
    assert_eq!(copied(&words, VERTICES, &[]), copied(&MOVER, VERTICES, &[]));
    words[6 * 3 + 1] &= !(1 << 30);
    assert_eq!(copied(&words, VERTICES, &[]), None);
}

#[test]
fn a_draw_that_changes_what_it_moves_is_not_a_copy() {
    let float = |vector: u32, channel: u32, value: f32| {
        (reg::FLOAT_CONSTANTS + 4 * vector + channel, value.to_bits())
    };
    let format = |info: u32| float(STREAM, 2, EXPORT_BIAS as f32 + info as f32);
    let half_words = FORMAT_16_16_16_16 << 8;
    let refused = [
        (
            "other byte order in the buffer",
            (BUFFER + 1, BUFFER_BYTES | 1),
        ),
        (
            "a buffer shorter than the draw",
            (BUFFER + 1, BUFFER_BYTES / 2 | BUFFER_ORDER),
        ),
        ("normalized numbers", format(half_words | EXPORT_ORDER)),
        (
            "another format",
            format(38 << 8 | EXPORT_UNSIGNED_INTEGER | EXPORT_ORDER),
        ),
        ("gaps between vertices", float(FACTORS, 3, 16.0)),
        ("vertices over each other", float(FACTORS, 3, 4.0)),
        ("pieces in another order", float(FACTORS, 2, -4.0)),
        ("a fraction of an element", float(FACTORS, 3, 8.5)),
        ("elements below the stream", float(FIRST_INDEX, 0, 1.0)),
        ("not a number", float(FACTORS, 3, f32::NAN)),
    ];
    for (what, change) in refused {
        assert_eq!(copied(&MOVER, VERTICES, &[change]), None, "{what}");
    }
    assert_eq!(copied(&MOVER, VERTICES + 1, &[]), None, "past the buffer");
    assert_eq!(copied(&MOVER, 0, &[]), None, "no vertices");
}

/// Each instruction with each of its bits turned over is either no copy at all or still the
/// same one (bits the instruction does not use), except where the bit names another place.
#[test]
fn no_changed_bit_of_the_shader_gives_a_copy_that_leaves_bytes_out() {
    for bit in 0..MOVER.len() as u32 * 32 {
        let mut words = MOVER;
        words[(bit / 32) as usize] ^= 1 << (bit % 32);
        if let Some(copy) = copied(&words, VERTICES, &[]) {
            assert_eq!(copy.bytes, BUFFER_BYTES, "bit {bit}");
            assert_eq!(copy.destination, DESTINATION, "bit {bit}");
            assert_eq!(copy.source, SOURCE, "bit {bit}");
        }
    }
}
