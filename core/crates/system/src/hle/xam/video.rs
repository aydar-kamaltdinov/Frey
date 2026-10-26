//! Video queries of xam.xex.
//!
//! XVIDEO_MODE as NFS reads it (8244032C: width at +0x0 compared with 1280, widescreen flag at
//! +0xC): width, height, interlaced, widescreen, high definition, refresh rate (float),
//! video standard, then the pixel clock and reserved words (`kernel::video::video_mode_words`).

use frey_cpu::memory::Memory;

use super::super::{Call, Failure, Outcome};
use crate::kernel::video;

pub fn x_get_video_mode(call: &mut Call) -> Result<Outcome, Failure> {
    let out = call.argument_u32(0);
    let fields = video::video_mode_words();
    for (index, value) in fields.iter().enumerate() {
        call.memory.write_u32(out + 4 * index as u32, *value)?;
    }
    Ok(Outcome::Return(0))
}
