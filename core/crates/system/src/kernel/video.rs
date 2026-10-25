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
