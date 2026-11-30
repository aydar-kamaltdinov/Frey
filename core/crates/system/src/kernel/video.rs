// Copyright (C) 2026 Aydar Kamaltdinov
// SPDX-License-Identifier: GPL-3.0-only

//! The display configuration the system reports: a 720p HDMI output.
//! One place, so every query (XGetVideoMode, the Vd* functions later) agrees.

pub const WIDTH: u32 = 1280;
pub const HEIGHT: u32 = 720;
pub const INTERLACED: bool = false;
pub const WIDESCREEN: bool = true;
pub const HIGH_DEFINITION: bool = true;
pub const REFRESH_RATE: f32 = 60.0;
/// Video standard: NTSC-M (assumption: 1 = NTSC-M, 2 = NTSC-J, 3 = PAL-I)
pub const STANDARD: u32 = 1;

/// XVIDEO_MODE +0x1C: the pixel clock in MHz. Derived from NFS MW (825A76AC): it divides
/// VdGpuClockInMHz by this word (GPU clocks per pixel; a 0 there trapped as a division by
/// zero, twi at 825A76A0, entering a quick race). 1280x720 at 60 Hz has a 74.25 MHz pixel
/// clock (CEA-861). Approximation: the field's meaning is not documented in a source we hold.
pub const PIXEL_CLOCK_MHZ: u32 = 74;

/// XVIDEO_MODE fields as written by XGetVideoMode and VdQueryVideoMode (see `hle::xam::video`):
/// width, height, interlaced, widescreen, high definition, refresh rate (float), standard,
/// pixel clock, then reserved words written as 0 (the structure is 0x30 bytes with
/// Reserved[5] after the standard; callers keep it on the stack, so nothing is left unset).
pub fn video_mode_words() -> [u32; 12] {
    [
        WIDTH,
        HEIGHT,
        INTERLACED as u32,
        WIDESCREEN as u32,
        HIGH_DEFINITION as u32,
        REFRESH_RATE.to_bits(),
        STANDARD,
        PIXEL_CLOCK_MHZ,
        0,
        0,
        0,
        0,
    ]
}

/// VdQueryVideoFlags: bit 0 = widescreen (assumption: the only bit NFS tests, 825A7B00, in a
/// branch that adjusts the width to the aspect)
pub const VIDEO_FLAG_WIDESCREEN: u32 = 0x1;

pub fn video_flags() -> u32 {
    if WIDESCREEN {
        VIDEO_FLAG_WIDESCREEN
    } else {
        0
    }
}

/// The display controller state the kernel programs before a title starts: the viewport of the
/// video mode; the scanline reads as the top of the frame (frames are shown whole, no beam
/// position is modelled).
pub fn initialize_display_registers(registers: &mut frey_gpu::registers::Registers) {
    use frey_gpu::registers::{D1MODE_VIEWPORT_SIZE, DISPLAY_SCANLINE};
    registers.set(D1MODE_VIEWPORT_SIZE, WIDTH << 16 | HEIGHT);
    registers.set(DISPLAY_SCANLINE, 0);
}

/// XGetAVPack: the kind of video cable. Beyond Good & Evil HD (820B07E8) skips its own output
/// setup for 3, 4, 6 and 8, so those are the digital/HD packs; 6 is taken for our HDMI-like
/// output. Approximation: no source we hold names the values.
pub const AV_PACK: u32 = 6;

/// XGetVideoCapabilities: extra output abilities as flags. DOOM 3 BFG (821EAB00) prints
/// "XC_VIDEO_STEREOSCOPIC_3D_ENABLED" for bit 0 and "XC_VIDEO_STEREOSCOPIC_3D_720P_60HZ" for
/// bit 4, then turns stereo rendering on when both are set. No stereo 3D display is modelled,
/// so no bit is set (other bits are not named by a source we hold).
pub const VIDEO_CAPABILITIES: u32 = 0;

/// XGetDisplaySize: the low 16 bits are the screen size; 0 = not known. DOOM 3 BFG (821EABBC)
/// takes 0 as "use 100 cm screen width", otherwise derives the width from the value as a
/// 16:9 diagonal. The display has no physical size here, so 0 is reported.
pub const DISPLAY_SIZE: u32 = 0;
