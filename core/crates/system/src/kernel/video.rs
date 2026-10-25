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

/// XVIDEO_MODE fields as written by XGetVideoMode and VdQueryVideoMode (see `hle::xam::video`):
/// width, height, interlaced, widescreen, high definition, refresh rate (float), standard.
pub fn video_mode_words() -> [u32; 7] {
    [
        WIDTH,
        HEIGHT,
        INTERLACED as u32,
        WIDESCREEN as u32,
        HIGH_DEFINITION as u32,
        REFRESH_RATE.to_bits(),
        STANDARD,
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
