// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! Write-backs of resolve outputs into guest memory in the guest's texel format

use super::*;

/// A 1:5:5:5 texel as textures of the format are read (X in the low five bits, W the top bit)
fn read_1_5_5_5(bytes: [u8; 2]) -> [u8; 4] {
    let value = u16::from_le_bytes(bytes) as u32;
    let five = |shift: u32| (((value >> shift) & 31) * 255 / 31) as u8;
    [
        five(0),
        five(5),
        five(10),
        if value & 0x8000 != 0 { 255 } else { 0 },
    ]
}

#[test]
fn written_back_1_5_5_5_texels_read_back_as_written() {
    for texel in [
        [0, 0, 0, 0],
        [255, 255, 255, 255],
        [255, 0, 0, 255],
        [0, 132, 255, 0],
    ] {
        let mut out = [0u8; 2];
        pack_written_back_texel(&texel, &mut out);
        let back = read_1_5_5_5(out);
        for c in 0..4 {
            assert!(
                back[c].abs_diff(texel[c]) <= 4,
                "{texel:?} came back as {back:?}"
            );
        }
    }
}

#[test]
fn written_back_texels_take_the_guest_size_only() {
    let mut eight = [0u8; 1];
    pack_written_back_texel(&[200, 1, 2, 3], &mut eight);
    assert_eq!(eight, [200]);
    let mut wide = [0u8; 8];
    pack_written_back_texel(&[1, 2, 3, 4, 5, 6, 7, 8], &mut wide);
    assert_eq!(wide, [1, 2, 3, 4, 5, 6, 7, 8]);
}
